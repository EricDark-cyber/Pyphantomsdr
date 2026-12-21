#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "packet_decoder.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

py::dict position_to_dict(const APRSPosition& position) {
    py::dict out;
    out["lat"] = position.lat;
    out["lon"] = position.lon;
    out["symbol"] = position.symbol;
    out["comment"] = position.comment;
    return out;
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_packet, m) {
    m.doc() = "APRS / AX.25 packet decoder";

    py::class_<PacketDecoder>(m, "PacketDecoder")
        .def(py::init<double, double, double, double>(),
             py::arg("fs"), py::arg("baud") = 1200.0,
             py::arg("f_mark") = 1200.0, py::arg("f_space") = 2200.0)
        .def("process", [](PacketDecoder& self, py::array_t<double, py::array::c_style | py::array::forcecast> audio) {
            py::buffer_info buf = audio.request();
            if (buf.ndim != 1) throw std::runtime_error("Expected a 1D audio array");
            const double* ptr = static_cast<const double*>(buf.ptr);
            std::vector<double> values(ptr, ptr + buf.shape[0]);
            std::vector<std::string> messages;
            {
                py::gil_scoped_release release;
                messages = self.process(values);
            }
            return messages;
        })
        .def("stations", [](PacketDecoder& self) {
            py::dict out;
            for (const auto& item : self.stations()) out[item.first.c_str()] = position_to_dict(item.second);
            return out;
        })
        .def_property_readonly("frames", &PacketDecoder::frames);

    m.def("crc16_x25", [](py::bytes data) {
        std::string value = data;
        return PacketDecoder::crc16_x25(std::vector<uint8_t>(value.begin(), value.end()));
    });
    m.def("parse_ax25", [](py::bytes data) -> py::object {
        std::string value = data;
        auto text = PacketDecoder::parse_ax25(std::vector<uint8_t>(value.begin(), value.end()));
        if (text) return py::cast(*text);
        return py::none();
    });
    m.def("aprs_position", [](const std::string& info) -> py::object {
        auto position = PacketDecoder::aprs_position(info);
        if (position) return position_to_dict(*position);
        return py::none();
    });
}
