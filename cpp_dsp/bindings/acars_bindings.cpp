#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "acars_decoder.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

py::dict message_to_dict(const ACARSMessage& msg) {
    py::dict out;
    out["mode"] = msg.mode;
    out["registration"] = msg.registration;
    out["ack"] = msg.ack;
    out["label"] = msg.label;
    out["block"] = msg.block;
    out["text"] = msg.text;
    out["crc_ok"] = msg.crc_ok;
    return out;
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_acars, m) {
    m.doc() = "ACARS decoder";

    py::class_<ACARSDecoder>(m, "ACARSDecoder")
        .def(py::init<double>(), py::arg("fs"))
        .def("process", [](ACARSDecoder& self, py::array_t<float> audio) {
            py::buffer_info buf = audio.request();
            if (buf.ndim != 1) throw std::runtime_error("Expected a 1D float32 array");
            const float* ptr = static_cast<const float*>(buf.ptr);
            std::vector<float> values(ptr, ptr + buf.shape[0]);
            std::vector<ACARSMessage> messages;
            {
                py::gil_scoped_release release;
                messages = self.process(values);
            }
            py::list out;
            for (const auto& msg : messages) out.append(message_to_dict(msg));
            return out;
        })
        .def_property_readonly("count", &ACARSDecoder::count)
        .def_property_readonly("rejected", &ACARSDecoder::rejected)
        .def_property_readonly("unverified", &ACARSDecoder::unverified)
        .def("set_show_unverified", &ACARSDecoder::set_show_unverified);

    m.def("crc_block", [](py::bytes data) {
        std::string value = data;
        return ACARSDecoder::crc_block(std::vector<uint8_t>(value.begin(), value.end()));
    });
}
