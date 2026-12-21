#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "ais_decoder.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

template <typename T>
void set_optional(py::dict& dict, const char* key, const std::optional<T>& value) {
    if (value) dict[key] = *value;
}

py::dict message_to_dict(const AISMessage& msg) {
    py::dict out;
    out["type"] = msg.type;
    out["mmsi"] = msg.mmsi;
    set_optional(out, "status", msg.status);
    set_optional(out, "sog", msg.sog);
    set_optional(out, "cog", msg.cog);
    set_optional(out, "heading", msg.heading);
    set_optional(out, "second", msg.second);
    set_optional(out, "utc", msg.utc);
    set_optional(out, "imo", msg.imo);
    set_optional(out, "callsign", msg.callsign);
    set_optional(out, "name", msg.name);
    set_optional(out, "shiptype", msg.shiptype);
    set_optional(out, "destination", msg.destination);
    set_optional(out, "lat", msg.lat);
    set_optional(out, "lon", msg.lon);
    return out;
}

py::list messages_to_list(const std::vector<AISMessage>& messages) {
    py::list out;
    for (const auto& msg : messages) out.append(message_to_dict(msg));
    return out;
}

py::object decode_message_values(const std::vector<uint8_t>& values) {
    auto msg = AISDecoder::decode_message(values);
    if (msg) return message_to_dict(*msg);
    return py::none();
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_ais, m) {
    m.doc() = "AIS decoder";

    py::class_<AISDecoder>(m, "AISDecoder")
        .def(py::init<double>(), py::arg("fs"))
        .def("process", [](AISDecoder& self, py::array_t<float> signal) {
            py::buffer_info buf = signal.request();
            if (buf.ndim != 1) throw std::runtime_error("Expected a 1D float32 array");
            const float* ptr = static_cast<const float*>(buf.ptr);
            std::vector<float> values(ptr, ptr + buf.shape[0]);
            std::vector<AISMessage> messages;
            {
                py::gil_scoped_release release;
                messages = self.process(values);
            }
            return messages_to_list(messages);
        })
        .def("vessels", [](AISDecoder& self) {
            py::dict out;
            for (const auto& item : self.vessels()) {
                out[py::int_(item.first)] = message_to_dict(item.second);
            }
            return out;
        })
        .def_property_readonly("count", &AISDecoder::count)
        .def_property_readonly("ok", &AISDecoder::ok);

    m.def("crc16_x25", [](py::array_t<uint8_t> data) {
        py::buffer_info buf = data.request();
        const uint8_t* ptr = static_cast<const uint8_t*>(buf.ptr);
        std::vector<uint8_t> values(ptr, ptr + buf.shape[0]);
        return AISDecoder::crc16_x25(values);
    });
    m.def("crc16_x25", [](py::bytes data) {
        std::string value = data;
        return AISDecoder::crc16_x25(std::vector<uint8_t>(value.begin(), value.end()));
    });
    m.def("decode_message", [](py::array_t<uint8_t> data) -> py::object {
        py::buffer_info buf = data.request();
        const uint8_t* ptr = static_cast<const uint8_t*>(buf.ptr);
        std::vector<uint8_t> values(ptr, ptr + buf.shape[0]);
        return decode_message_values(values);
    });
    m.def("decode_message", [](py::bytes data) -> py::object {
        std::string value = data;
        return decode_message_values(std::vector<uint8_t>(value.begin(), value.end()));
    });
}
