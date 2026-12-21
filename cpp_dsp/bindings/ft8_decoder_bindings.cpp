#include <algorithm>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "ft8_decoder.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

std::vector<float> to_float_vector(py::array_t<float, py::array::c_style | py::array::forcecast> audio) {
    const auto info = audio.request();
    if (info.ndim != 1) throw std::runtime_error("Expected a 1D float32 array");
    const float* ptr = static_cast<const float*>(info.ptr);
    return std::vector<float>(ptr, ptr + info.shape[0]);
}

py::dict result_to_dict(const FT8DecodeResult& result) {
    py::dict out;
    py::array_t<uint8_t> bits(174);
    auto* bits_ptr = bits.mutable_data();
    std::copy(result.bits.begin(), result.bits.end(), bits_ptr);
    out["bits"] = bits;
    py::array_t<int64_t> tones(result.tones.size());
    auto* tones_ptr = tones.mutable_data();
    for (size_t i = 0; i < result.tones.size(); ++i) tones_ptr[i] = result.tones[i];
    out["tones"] = tones;
    out["frequency"] = result.frequency;
    out["start"] = result.start;
    out["snr"] = result.snr;
    out["guessed"] = result.guessed;
    return out;
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_ft8_decoder, m) {
    m.doc() = "FT8/FT4 FFT demodulator";
    py::class_<FT8Demodulator>(m, "FT8Demodulator")
        .def(py::init<double, std::string, std::vector<int>, std::vector<uint8_t>>(),
             py::arg("fs"), py::arg("mode"), py::arg("cq_pos"), py::arg("cq_val"))
        .def("one_pass", [](FT8Demodulator& self, py::array_t<float, py::array::c_style | py::array::forcecast> audio) {
            const auto values = to_float_vector(audio);
            std::vector<FT8DecodeResult> results;
            {
                py::gil_scoped_release release;
                results = self.one_pass(values);
            }
            py::list out;
            for (const auto& result : results) out.append(result_to_dict(result));
            return out;
        })
        .def_property_readonly("candidates", &FT8Demodulator::candidates);
}
