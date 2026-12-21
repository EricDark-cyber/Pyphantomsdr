#include <algorithm>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>

#include "pictures.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

std::vector<float> to_float_vector(py::array_t<float, py::array::c_style | py::array::forcecast> audio) {
    py::buffer_info buf = audio.request();
    if (buf.ndim != 1) throw std::runtime_error("Expected a 1D float32 array");
    const float* ptr = static_cast<const float*>(buf.ptr);
    return std::vector<float>(ptr, ptr + buf.shape[0]);
}

std::vector<double> to_double_vector(py::array_t<double, py::array::c_style | py::array::forcecast> values) {
    py::buffer_info buf = values.request();
    if (buf.ndim != 1) throw std::runtime_error("Expected a 1D array");
    const double* ptr = static_cast<const double*>(buf.ptr);
    return std::vector<double>(ptr, ptr + buf.shape[0]);
}

template <typename T>
py::array_t<T> to_array(const std::vector<T>& values) {
    return py::array_t<T>(values.size(), values.data());
}

std::function<void(const std::string&)> make_emit(py::function emit) {
    return [emit](const std::string& value) {
        py::gil_scoped_acquire gil;
        emit(value);
    };
}

py::list gray_rows(const std::vector<std::vector<uint8_t>>& rows) {
    py::list out;
    for (const auto& row : rows) out.append(to_array(row));
    return out;
}

py::list color_rows(const std::vector<std::vector<std::array<uint8_t, 3>>>& rows) {
    py::list out;
    for (const auto& row : rows) {
        py::array_t<uint8_t> array({row.size(), static_cast<size_t>(3)});
        auto* ptr = array.mutable_data();
        for (size_t i = 0; i < row.size(); ++i) {
            for (int k = 0; k < 3; ++k) ptr[3 * i + k] = row[i][k];
        }
        out.append(array);
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_pictures, m) {
    m.doc() = "FAX/SSTV frequency tracking and color conversion";

    py::class_<FrequencyTrack>(m, "FrequencyTrack")
        .def(py::init<double, double, double>())
        .def("process", [](FrequencyTrack& self, py::array_t<float, py::array::c_style | py::array::forcecast> audio) {
            auto values = to_float_vector(audio);
            std::pair<std::vector<double>, std::vector<double>> result;
            {
                py::gil_scoped_release release;
                result = self.process(values);
            }
            return py::make_tuple(to_array(result.first), to_array(result.second));
        });

    m.def("tone_strength", [](py::array_t<double, py::array::c_style | py::array::forcecast> values,
                              double fs, double hz) {
        return tone_strength(to_double_vector(values), fs, hz);
    });
    m.def("ycc_to_rgb", [](py::array_t<double, py::array::c_style | py::array::forcecast> y,
                           py::array_t<double, py::array::c_style | py::array::forcecast> cr,
                           py::array_t<double, py::array::c_style | py::array::forcecast> cb) {
        auto rgb = ycc_to_rgb(to_double_vector(y), to_double_vector(cr), to_double_vector(cb));
        py::array_t<uint8_t> out({rgb.size(), static_cast<size_t>(3)});
        auto* ptr = out.mutable_data();
        for (size_t i = 0; i < rgb.size(); ++i) {
            for (int k = 0; k < 3; ++k) ptr[3 * i + k] = rgb[i][k];
        }
        return out;
    });

    py::class_<FaxDecoder>(m, "FaxDecoder")
        .def(py::init([](double fs, py::function emit, double lpm) {
            return new FaxDecoder(fs, make_emit(emit), lpm);
        }), py::arg("fs"), py::arg("emit"), py::arg("lpm") = 120.0)
        .def("process", [](FaxDecoder& self, py::array_t<float, py::array::c_style | py::array::forcecast> audio) {
            auto values = to_float_vector(audio);
            py::gil_scoped_release release;
            self.process(values);
        })
        .def("take_rows", [](FaxDecoder& self) { return gray_rows(self.take_rows()); })
        .def("status", &FaxDecoder::status)
        .def_property_readonly("image_id", &FaxDecoder::image_id)
        .def_property_readonly("finished", &FaxDecoder::finished)
        .def_property_readonly("lines", &FaxDecoder::lines)
        .def_property_readonly("phased", &FaxDecoder::phased)
        .def_property_readonly("history", [](FaxDecoder& self) { return to_array(self.history()); });

    py::class_<SSTVDecoder>(m, "SSTVDecoder")
        .def(py::init([](double fs, py::function emit) {
            return new SSTVDecoder(fs, make_emit(emit));
        }), py::arg("fs"), py::arg("emit"))
        .def("set_mode_lines", &SSTVDecoder::set_mode_lines)
        .def("process", [](SSTVDecoder& self, py::array_t<float, py::array::c_style | py::array::forcecast> audio) {
            auto values = to_float_vector(audio);
            py::gil_scoped_release release;
            self.process(values);
        })
        .def("take_rows", [](SSTVDecoder& self) { return color_rows(self.take_rows()); })
        .def("status", &SSTVDecoder::status)
        .def_property_readonly("image_id", &SSTVDecoder::image_id)
        .def_property_readonly("finished", &SSTVDecoder::finished)
        .def_property_readonly("lines", &SSTVDecoder::lines)
        .def_property_readonly("line", &SSTVDecoder::line)
        .def_property_readonly("mode_name", &SSTVDecoder::mode_name)
        .def_property_readonly("freq_offset_hz", &SSTVDecoder::freq_offset_hz)
        .def_property_readonly("history", [](SSTVDecoder& self) { return to_array(self.history()); });

    py::class_<HellDecoder>(m, "HellDecoder")
        .def(py::init([](double fs, double center, py::function emit) {
            return new HellDecoder(fs, center, make_emit(emit));
        }), py::arg("fs"), py::arg("center"), py::arg("emit"))
        .def("process", [](HellDecoder& self, py::array_t<float, py::array::c_style | py::array::forcecast> audio) {
            auto values = to_float_vector(audio);
            py::gil_scoped_release release;
            self.process(values);
        })
        .def("take_rows", [](HellDecoder& self) { return gray_rows(self.take_rows()); })
        .def("tape", [](HellDecoder& self) {
            const auto rows = self.tape();
            py::array_t<uint8_t> out({rows.size(), static_cast<size_t>(420)});
            auto* ptr = out.mutable_data();
            for (size_t i = 0; i < rows.size(); ++i) {
                std::copy(rows[i].begin(), rows[i].end(), ptr + i * 420);
            }
            return out;
        })
        .def("status", &HellDecoder::status)
        .def_property_readonly("count", &HellDecoder::count)
        .def_property_readonly("image_id", &HellDecoder::image_id)
        .def_property_readonly("finished", &HellDecoder::finished)
        .def_property_readonly("history", [](HellDecoder& self) { return to_array(self.history()); });
}
