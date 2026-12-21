#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <pybind11/stl.h>

#include "poly_ddc.h"

namespace py = pybind11;
using namespace sdr_dsp;

// Helper to convert numpy array to vector<complex<float>>
static std::vector<std::complex<float>> numpy_to_complex128(
    const py::array_t<float>& arr) {
    py::buffer_info buf = arr.request();
    if (buf.ndim != 1) {
        throw std::runtime_error("Expected 1D array");
    }
    // Check if it's complex (interleaved real/imag or complex64)
    const float* ptr = static_cast<const float*>(buf.ptr);
    size_t n = buf.shape[0];

    std::vector<std::complex<float>> result;
    result.reserve(n / 2);
    for (size_t i = 0; i + 1 < n; i += 2) {
        result.emplace_back(ptr[i], ptr[i + 1]);
    }
    return result;
}

// Helper to convert vector<complex<float>> to numpy array
static py::array_t<float> complex_to_numpy(
    const std::vector<std::complex<float>>& vec) {
    size_t n = vec.size() * 2;
    auto result = py::array_t<float>(n);
    float* ptr = static_cast<float*>(result.mutable_data());
    for (size_t i = 0; i < vec.size(); ++i) {
        ptr[2 * i] = vec[i].real();
        ptr[2 * i + 1] = vec[i].imag();
    }
    return result;
}

PYBIND11_MODULE(sdr_dsp, m) {
    m.doc() = "SDR DSP library in C++ with Python bindings";

    py::class_<PolyDDC>(m, "PolyDDC")
        .def(py::init<double, int, double>(),
             py::arg("fs_in"), py::arg("decim"), py::arg("pass_hz"))
        .def("set_offset", &PolyDDC::set_offset, py::arg("offset_hz"))
        .def("process", [](PolyDDC& self, py::array_t<float> x) {
            auto vec = numpy_to_complex128(x);
            auto result = self.process(vec);
            return complex_to_numpy(result);
        }, py::arg("x"))
        .def_property_readonly("decim", &PolyDDC::decim)
        .def_property_readonly("fs_in", &PolyDDC::fs_in)
        .def_property_readonly("fs_out", &PolyDDC::fs_out);
}
