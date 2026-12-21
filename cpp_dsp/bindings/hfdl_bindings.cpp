#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <pybind11/stl.h>

#include "hfdl.h"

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

template <typename T>
py::array_t<T> to_array(const std::vector<T>& values) {
    return py::array_t<T>(values.size(), values.data());
}

py::bytes to_py_bytes(const std::vector<uint8_t>& data) {
    return py::bytes(reinterpret_cast<const char*>(data.data()), data.size());
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_hfdl, m) {
    m.doc() = "HFDL coding and Viterbi decoder";

    m.def("crc16", [](py::buffer data) {
        py::buffer_info info = data.request();
        const uint8_t* ptr = static_cast<const uint8_t*>(info.ptr);
        return hfdl_crc16(std::vector<uint8_t>(ptr, ptr + info.size));
    });
    m.def("conv_encode", [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> bits) {
        return to_array(hfdl_conv_encode(to_vector(bits)));
    });
    m.def("viterbi", [](py::array_t<double, py::array::c_style | py::array::forcecast> llr) {
        auto values = to_vector(llr);
        std::vector<uint8_t> bits;
        {
            py::gil_scoped_release release;
            bits = hfdl_viterbi(values);
        }
        return to_array(bits);
    });
    m.def("interleaver", [](int mode_index) { return to_array(hfdl_interleaver(mode_index)); });
    m.def("capacity", &hfdl_capacity);
    m.def("preamble_symbols", &hfdl_preamble_symbols, py::arg("mode_index"), py::arg("sign_a2") = 1.0,
          py::arg("sign_m") = 1.0, py::arg("sign_t") = 1.0);
    m.def("burst_symbols", [](py::bytes pdu, int mode_index, bool prekey) {
        std::string value = pdu;
        return to_array(hfdl_burst_symbols(std::vector<uint8_t>(value.begin(), value.end()), mode_index, prekey));
    }, py::arg("pdu"), py::arg("mode_index") = 1, py::arg("prekey") = true);
}
