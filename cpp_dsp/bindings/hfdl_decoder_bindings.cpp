#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include "hfdl_decoder.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

std::vector<float> to_float_vector(py::array_t<float, py::array::c_style | py::array::forcecast> audio) {
    const auto info = audio.request();
    if (info.ndim != 1) throw std::runtime_error("Expected a 1D float32 array");
    const float* ptr = static_cast<const float*>(info.ptr);
    return std::vector<float>(ptr, ptr + info.shape[0]);
}

py::dict pdu_to_dict(const HFDLPDU& pdu) {
    py::dict out;
    out["data"] = py::bytes(reinterpret_cast<const char*>(pdu.data.data()), pdu.data.size());
    out["mode"] = pdu.mode;
    out["rate"] = pdu.rate;
    out["snr"] = pdu.snr;
    out["offset"] = pdu.offset;
    out["start"] = pdu.start;
    out["taps"] = py::make_tuple(pdu.taps_lo, pdu.taps_hi);
    out["signs"] = py::make_tuple(pdu.signs[0], pdu.signs[1], pdu.signs[2]);
    out["simple"] = pdu.simple;
    return out;
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_hfdl_decoder, m) {
    m.doc() = "HFDL demodulator";
    py::class_<HFDLDemodulator>(m, "HFDLDemodulator")
        .def(py::init([](double fs, py::object callback) {
            HFDLDemodulator::Callback cpp_callback;
            if (!callback.is_none()) {
                cpp_callback = [callback](const HFDLPDU& pdu) {
                    py::gil_scoped_acquire gil;
                    return callback(pdu_to_dict(pdu)).cast<bool>();
                };
            }
            return new HFDLDemodulator(fs, std::move(cpp_callback));
        }), py::arg("fs"), py::arg("callback") = py::none())
        .def("process", [](HFDLDemodulator& self, py::array_t<float, py::array::c_style | py::array::forcecast> audio) {
            auto values = to_float_vector(audio);
            py::gil_scoped_release release;
            self.process(values);
        })
        .def("flush", [](HFDLDemodulator& self) {
            py::gil_scoped_release release;
            self.flush();
        })
        .def_property_readonly("bursts", &HFDLDemodulator::bursts)
        .def_property_readonly("good", &HFDLDemodulator::good)
        .def_property_readonly("ok", &HFDLDemodulator::ok);
}
