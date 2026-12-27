#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>

#include "lora.h"

namespace py = pybind11;

namespace {

using ComplexArray = py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast>;

std::vector<std::complex<float>> to_complex_vector(const ComplexArray& values) {
    const py::buffer_info buf = values.request();
    if (buf.ndim != 1) throw std::runtime_error("Expected a 1D complex64 array");
    const auto* ptr = static_cast<const std::complex<float>*>(buf.ptr);
    return std::vector<std::complex<float>>(ptr, ptr + buf.shape[0]);
}

}

PYBIND11_MODULE(sdr_dsp_lora, m) {
    m.doc() = "C++ LoRa preamble detection";
    m.def("find_preamble", [](ComplexArray samples, double fs, int sf, double bandwidth) -> py::object {
        const auto values = to_complex_vector(samples);
        std::optional<std::pair<int, double>> result;
        {
            py::gil_scoped_release release;
            result = sdr_dsp::find_preamble(values, fs, sf, bandwidth);
        }
        if (!result) return py::none();
        return py::make_tuple(result->first, result->second);
    }, py::arg("buffer"), py::arg("fs"), py::arg("sf"), py::arg("bandwidth"));
    m.def("screen_preamble", [](ComplexArray samples, double fs, int sf, double bandwidth) -> py::object {
        const auto values = to_complex_vector(samples);
        std::optional<std::pair<int, double>> result;
        {
            py::gil_scoped_release release;
            result = sdr_dsp::screen_preamble(values, fs, sf, bandwidth);
        }
        if (!result) return py::none();
        return py::make_tuple(result->first, result->second);
    }, py::arg("buffer"), py::arg("fs"), py::arg("sf"), py::arg("bandwidth"));
}
