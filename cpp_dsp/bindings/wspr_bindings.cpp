#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "wspr_decoder.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

py::object unpack_object(const std::vector<uint8_t>& bits) {
    auto msg = WSPRDecoder::unpack(bits);
    if (!msg) return py::none();
    return py::make_tuple(msg->call, msg->locator, msg->dbm);
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_wspr, m) {
    m.doc() = "WSPR decoder";

    py::class_<WSPRDecoder>(m, "WSPRDecoder")
        .def(py::init<double>(), py::arg("fs"))
        .def("process", [](WSPRDecoder& self, py::array_t<float> audio, double now) {
            py::buffer_info buf = audio.request();
            if (buf.ndim != 1) throw std::runtime_error("Expected a 1D float32 array");
            const float* ptr = static_cast<const float*>(buf.ptr);
            std::vector<float> values(ptr, ptr + buf.shape[0]);
            std::vector<std::string> messages;
            {
                py::gil_scoped_release release;
                messages = self.process(values, now);
            }
            return messages;
        }, py::arg("audio"), py::arg("now"))
        .def("messages", &WSPRDecoder::messages)
        .def_property_readonly("decodes", &WSPRDecoder::decodes)
        .def_property_readonly("fs_d", &WSPRDecoder::fs_d)
        .def("status", &WSPRDecoder::status);

    m.def("sync_seq", &WSPRDecoder::sync_seq);
    m.def("interleave", &WSPRDecoder::interleave);
    m.def("pack", &WSPRDecoder::pack);
    m.def("unpack", &unpack_object);
    m.def("convolve", &WSPRDecoder::convolve);
    m.def("encode", &WSPRDecoder::encode);
    m.def("sequential_decode", &WSPRDecoder::sequential_decode);
}
