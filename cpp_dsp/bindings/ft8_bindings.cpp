#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "ft8.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

template <typename T>
std::vector<T> to_vector(py::array_t<T, py::array::c_style | py::array::forcecast> values) {
    py::buffer_info buf = values.request();
    if (buf.ndim != 1) throw std::runtime_error("Expected a 1D array");
    const T* ptr = static_cast<const T*>(buf.ptr);
    return std::vector<T>(ptr, ptr + buf.shape[0]);
}

std::vector<int> to_int_vector(py::array_t<int64_t, py::array::c_style | py::array::forcecast> values) {
    auto input = to_vector(values);
    return std::vector<int>(input.begin(), input.end());
}

template <typename T>
py::array_t<T> to_array(const std::vector<T>& values) {
    return py::array_t<T>(values.size(), values.data());
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_ft8, m) {
    m.doc() = "FT8/FT4 CRC and tone synthesis";

    m.def("crc14", [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> bits) {
        auto crc = ft8_crc14(to_vector(bits));
        return py::cast(crc);
    });
    m.def("check_crc14", [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> bits) {
        return ft8_check_crc14(to_vector(bits));
    });
    m.def("add_crc14", [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> bits) {
        auto message = ft8_add_crc14(to_vector(bits));
        return py::cast(message);
    });
    m.def("encode_tones", [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> msg77,
                             const std::string& mode) {
        return to_array(ft8_encode_tones(to_vector(msg77), mode));
    }, py::arg("msg77"), py::arg("mode") = "FT8");
    m.def("phase", [](py::array_t<int64_t, py::array::c_style | py::array::forcecast> tones,
                      double fs, double f0, double tsym, double bt) {
        return to_array(ft8_phase(to_int_vector(tones), fs, f0, tsym, bt));
    }, py::arg("tones"), py::arg("fs"), py::arg("f0"), py::arg("tsym"), py::arg("bt") = 0.0);
    m.def("synth", [](py::array_t<int64_t, py::array::c_style | py::array::forcecast> tones,
                      double fs, double f0, const std::string& mode, bool gfsk) {
        return to_array(ft8_synth(to_int_vector(tones), fs, f0, mode, gfsk));
    }, py::arg("tones"), py::arg("fs"), py::arg("f0"), py::arg("mode") = "FT8", py::arg("gfsk") = true);
}
