#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>

#include "spectrum.h"

namespace py = pybind11;

namespace {

using ComplexArray = py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast>;
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

std::vector<std::complex<float>> to_complex_vector(const ComplexArray& values) {
    const py::buffer_info buf = values.request();
    if (buf.ndim != 1) throw std::runtime_error("Expected a 1D complex64 array");
    const auto* ptr = static_cast<const std::complex<float>*>(buf.ptr);
    return std::vector<std::complex<float>>(ptr, ptr + buf.shape[0]);
}

std::vector<float> to_float_vector(const FloatArray& values) {
    const py::buffer_info buf = values.request();
    if (buf.ndim != 1) throw std::runtime_error("Expected a 1D float32 array");
    const float* ptr = static_cast<const float*>(buf.ptr);
    return std::vector<float>(ptr, ptr + buf.shape[0]);
}

py::array_t<double> fft_power(ComplexArray samples, FloatArray window, int fft_size) {
    const auto sample_values = to_complex_vector(samples);
    const auto window_values = to_float_vector(window);
    std::vector<double> out;
    {
        py::gil_scoped_release release;
        out = sdr_dsp::fft_power(sample_values, window_values, fft_size);
    }
    return py::array_t<double>(out.size(), out.data());
}

py::array_t<float> power_spectrum_db(ComplexArray iq, FloatArray window, int nfft, int max_avg) {
    const auto iq_values = to_complex_vector(iq);
    const auto window_values = to_float_vector(window);
    std::vector<float> out;
    {
        py::gil_scoped_release release;
        out = sdr_dsp::power_spectrum_db(iq_values, window_values, nfft, max_avg);
    }
    return py::array_t<float>(out.size(), out.data());
}

}

PYBIND11_MODULE(sdr_dsp_spectrum, m) {
    m.doc() = "C++ FFT and averaged spectrum calculation";
    m.def("fft_power", &fft_power, py::arg("samples"), py::arg("window"), py::arg("fft_size"));
    m.def("power_spectrum_db", &power_spectrum_db,
          py::arg("iq"), py::arg("window"), py::arg("nfft"), py::arg("max_avg"));
}
