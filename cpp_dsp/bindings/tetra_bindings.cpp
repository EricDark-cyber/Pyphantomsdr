#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include "tetra_demod.h"

namespace py = pybind11;
using namespace sdr_dsp;

PYBIND11_MODULE(sdr_dsp_tetra, m) {
    m.doc() = "TETRA π/4-DQPSK demodulator";

    py::class_<TetraDemod>(m, "TetraDemod")
        .def(py::init([](double fs, py::function bits_cb, py::function status_cb) {
            auto bits_fn = [bits_cb](const std::vector<int8_t>& bits) {
                py::gil_scoped_acquire gil;
                auto arr = py::array_t<int8_t>(bits.size());
                auto ptr = static_cast<int8_t*>(arr.mutable_data());
                std::copy(bits.begin(), bits.end(), ptr);
                bits_cb(arr);
            };
            auto status_fn = [status_cb](const std::string& msg) {
                py::gil_scoped_acquire gil;
                status_cb(msg);
            };
            return new TetraDemod(fs, bits_fn, status_fn);
        }), py::arg("fs"), py::arg("bits_cb") = py::none(), py::arg("status_cb") = py::none())
        .def("process", [](TetraDemod& self, py::array_t<float> z) {
            py::buffer_info buf = z.request();
            if (buf.ndim != 1) {
                throw std::runtime_error("Expected 1D array");
            }
            // Interleaved complex: real, imag, real, imag, ...
            const float* ptr = static_cast<const float*>(buf.ptr);
            size_t n = buf.shape[0] / 2;
            std::vector<std::complex<float>> samples;
            samples.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                samples.emplace_back(ptr[2 * i], ptr[2 * i + 1]);
            }
            py::gil_scoped_release release;
            self.process(samples);
        })
        .def("reset", &TetraDemod::reset)
        .def_property_readonly("locked", &TetraDemod::locked)
        .def_property_readonly("quality", &TetraDemod::quality)
        .def_property_readonly("freq_error_hz", &TetraDemod::freq_error_hz)
        .def("status", &TetraDemod::status)
        .def("get_last_burst", [](TetraDemod& self) {
            auto bits = self.get_last_burst();
            auto arr = py::array_t<int8_t>(bits.size());
            auto ptr = static_cast<int8_t*>(arr.mutable_data());
            std::copy(bits.begin(), bits.end(), ptr);
            return arr;
        });
}
