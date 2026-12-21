#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "audio_fx.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

std::vector<float> to_vector(py::array_t<float> audio) {
    py::buffer_info buf = audio.request();
    if (buf.ndim != 1) throw std::runtime_error("Expected a 1D float32 array");
    const float* ptr = static_cast<const float*>(buf.ptr);
    return std::vector<float>(ptr, ptr + buf.shape[0]);
}

py::array_t<float> to_array(const std::vector<float>& values) {
    return py::array_t<float>(values.size(), values.data());
}

template <typename F>
auto without_gil(F&& fn) -> decltype(fn()) {
    py::gil_scoped_release release;
    return fn();
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_audiofx, m) {
    m.doc() = "Audio filters and noise reduction";

    py::class_<StreamFIR>(m, "StreamFIR")
        .def(py::init<const std::vector<double>&>())
        .def("process", [](StreamFIR& self, py::array_t<float> x) {
            auto values = to_vector(x);
            return to_array(without_gil([&] { return self.process(values); }));
        });

    py::class_<Biquad>(m, "Biquad")
        .def(py::init<>())
        .def("set_peaking", &Biquad::set_peaking)
        .def("set_notch", &Biquad::set_notch)
        .def("process", [](Biquad& self, py::array_t<float> x) {
            auto values = to_vector(x);
            return to_array(without_gil([&] { return self.process(values); }));
        })
        .def_property_readonly("enabled", &Biquad::enabled);

    py::class_<Contour>(m, "Contour")
        .def(py::init<double>())
        .def("configure", &Contour::configure, py::arg("enabled"), py::arg("freq") = 1500.0,
             py::arg("gain_db") = 0.0, py::arg("width_hz") = 800.0)
        .def("process", [](Contour& self, py::array_t<float> x) {
            auto values = to_vector(x);
            return to_array(without_gil([&] { return self.process(values); }));
        })
        .def_property_readonly("enabled", &Contour::enabled);

    py::class_<APF>(m, "APF")
        .def(py::init<double>())
        .def("configure", &APF::configure, py::arg("enabled"), py::arg("center") = 700.0,
             py::arg("width_hz") = 100.0, py::arg("gain_db") = 12.0)
        .def("process", [](APF& self, py::array_t<float> x) {
            auto values = to_vector(x);
            return to_array(without_gil([&] { return self.process(values); }));
        })
        .def_property_readonly("enabled", &APF::enabled);

    py::class_<DeepNotch>(m, "DeepNotch")
        .def(py::init<double>())
        .def("configure", &DeepNotch::configure, py::arg("enabled"), py::arg("freq") = 1000.0,
             py::arg("q") = 30.0)
        .def("process", [](DeepNotch& self, py::array_t<float> x) {
            auto values = to_vector(x);
            return to_array(without_gil([&] { return self.process(values); }));
        })
        .def_property_readonly("enabled", &DeepNotch::enabled);

    py::class_<AudioFX>(m, "AudioFX")
        .def(py::init<double, bool>(), py::arg("fs"), py::arg("sharp") = true)
        .def("configure", &AudioFX::configure, py::arg("notches") = std::vector<std::pair<double, double>>{},
             py::arg("bass_db") = 0.0, py::arg("treble_db") = 0.0)
        .def("process", [](AudioFX& self, py::array_t<float> x) {
            auto values = to_vector(x);
            return to_array(without_gil([&] { return self.process(values); }));
        })
        .def_property_readonly("active", &AudioFX::active);

    py::class_<NeuralNR>(m, "NeuralNR")
        .def(py::init<int>(), py::arg("fs") = 48000)
        .def("set_enabled", &NeuralNR::set_enabled)
        .def("process", [](NeuralNR& self, py::array_t<float> x) {
            auto values = to_vector(x);
            return to_array(without_gil([&] { return self.process(values); }));
        })
        .def_property_readonly("enabled", &NeuralNR::enabled)
        .def_property_readonly("available", &NeuralNR::available);

    m.def("lowpass_taps", &lowpass_taps, py::arg("cutoff_hz"), py::arg("fs"), py::arg("ntaps"),
          py::arg("beta") = 8.0);
    m.def("taps_for_transition", &taps_for_transition, py::arg("fs"), py::arg("transition_hz"),
          py::arg("lo") = 31, py::arg("hi") = 1501);
}
