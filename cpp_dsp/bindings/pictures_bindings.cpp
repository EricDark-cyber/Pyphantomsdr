#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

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

}  // namespace

PYBIND11_MODULE(sdr_dsp_pictures, m) {
    m.doc() = "FAX/SSTV frequency tracking and color conversion";

    py::class_<FrequencyTrack>(m, "FrequencyTrack")
        .def(py::init<double, double, double>())
        .def("process", [](FrequencyTrack& self, py::array_t<float, py::array::c_style | py::array::forcecast> audio) {
            auto result = self.process(to_float_vector(audio));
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
}
