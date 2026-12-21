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

// Helper to convert vector<complex<float>> to a complex64 numpy array
static py::array_t<std::complex<float>> complex_to_numpy(
    const std::vector<std::complex<float>>& vec) {
    return py::array_t<std::complex<float>>(vec.size(), vec.data());
}

PYBIND11_MODULE(sdr_dsp_poly, m) {
    m.doc() = "SDR DSP library in C++ with Python bindings";

    py::class_<PolyDDC>(m, "PolyDDC")
        .def(py::init<double, int, double>(),
             py::arg("fs_in"), py::arg("decim"), py::arg("pass_hz"))
        .def("set_offset", &PolyDDC::set_offset, py::arg("offset_hz"))
        .def("process", [](PolyDDC& self, py::array_t<std::complex<float>> x) {
            py::buffer_info buf = x.request();
            if (buf.ndim != 1) {
                throw std::runtime_error("Expected a 1D complex64 array");
            }
            const auto* ptr = static_cast<const std::complex<float>*>(buf.ptr);
            std::vector<std::complex<float>> vec(ptr, ptr + buf.shape[0]);
            std::vector<std::complex<float>> out;
            {
                py::gil_scoped_release release;
                out = self.process(vec);
            }
            return complex_to_numpy(out);
        }, py::arg("x"))
        .def("process", [](PolyDDC& self, py::array_t<float> x) {
            auto vec = numpy_to_complex128(x);
            std::vector<std::complex<float>> out;
            {
                py::gil_scoped_release release;
                out = self.process(vec);
            }
            return complex_to_numpy(out);
        }, py::arg("x"))
        .def_property_readonly("decim", &PolyDDC::decim)
        .def_property_readonly("fs_in", &PolyDDC::fs_in)
        .def_property_readonly("fs_out", &PolyDDC::fs_out);
}
