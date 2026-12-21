#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <pybind11/stl.h>

#include "adsb_decoder.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

template <typename T>
void set_optional(py::dict& dict, const char* key, const std::optional<T>& value) {
    if (value) dict[key] = *value;
}

py::dict message_to_dict(const ADSBMessage& msg) {
    py::dict out;
    out["df"] = msg.df;
    out["icao"] = msg.icao;
    out["bits"] = msg.bits;
    out["raw"] = msg.raw;
    out["crc_ok"] = msg.crc_ok;
    out["time"] = msg.time;
    out["df_name"] = msg.df_name;
    if (msg.fixed) out["fixed"] = true;
    set_optional(out, "tc", msg.tc);
    set_optional(out, "callsign", msg.callsign);
    set_optional(out, "altitude", msg.altitude);
    set_optional(out, "lat", msg.lat);
    set_optional(out, "lon", msg.lon);
    set_optional(out, "speed", msg.speed);
    set_optional(out, "heading", msg.heading);
    set_optional(out, "vrate", msg.vrate);
    set_optional(out, "squawk", msg.squawk);
    set_optional(out, "ca", msg.ca);
    return out;
}

py::list messages_to_list(const std::vector<ADSBMessage>& messages) {
    py::list out;
    for (const auto& msg : messages) out.append(message_to_dict(msg));
    return out;
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_adsb, m) {
    m.doc() = "ADS-B / Mode S decoder";

    py::class_<ADSBDecoder>(m, "ADSBDecoder")
        .def(py::init<double>(), py::arg("fs"))
        .def("process_iq", [](ADSBDecoder& self, py::array_t<std::complex<float>> iq, double time) {
            py::buffer_info buf = iq.request();
            if (buf.ndim != 1) throw std::runtime_error("Expected a 1D complex64 array");
            const auto* ptr = static_cast<const std::complex<float>*>(buf.ptr);
            std::vector<std::complex<float>> values(ptr, ptr + buf.shape[0]);
            std::vector<ADSBMessage> messages;
            {
                py::gil_scoped_release release;
                messages = self.process_iq(values, time);
            }
            return messages_to_list(messages);
        }, py::arg("iq"), py::arg("time"))
        .def("process_magnitude", [](ADSBDecoder& self, py::array_t<float> magnitude, double time) {
            py::buffer_info buf = magnitude.request();
            if (buf.ndim != 1) throw std::runtime_error("Expected a 1D float32 array");
            const float* ptr = static_cast<const float*>(buf.ptr);
            std::vector<float> values(ptr, ptr + buf.shape[0]);
            std::vector<ADSBMessage> messages;
            {
                py::gil_scoped_release release;
                messages = self.process_magnitude(values, time);
            }
            return messages_to_list(messages);
        }, py::arg("magnitude"), py::arg("time"))
        .def("aircraft", [](ADSBDecoder& self) {
            py::dict out;
            for (const auto& item : self.aircraft()) out[item.first.c_str()] = message_to_dict(item.second);
            return out;
        })
        .def_property_readonly("count", &ADSBDecoder::count)
        .def_property_readonly("rejected", &ADSBDecoder::rejected)
        .def_property_readonly("corrected", &ADSBDecoder::corrected)
        .def("set_fix", &ADSBDecoder::set_fix);

    m.def("crc24_bytes", [](py::array_t<uint8_t> data) {
        py::buffer_info buf = data.request();
        const uint8_t* ptr = static_cast<const uint8_t*>(buf.ptr);
        std::vector<uint8_t> values(ptr, ptr + buf.shape[0]);
        return ADSBDecoder::crc24_bytes(values);
    });
    m.def("decode_ac13", &ADSBDecoder::decode_ac13);
    m.def("decode_id13", &ADSBDecoder::decode_id13);
}
