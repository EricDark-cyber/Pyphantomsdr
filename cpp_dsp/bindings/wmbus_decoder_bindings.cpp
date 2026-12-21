#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include "wmbus_decoder.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

std::vector<std::complex<float>> to_complex_vector(
    py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast> values) {
    py::buffer_info buf = values.request();
    if (buf.ndim != 1) throw std::runtime_error("Expected a 1D complex64 array");
    const std::complex<float>* ptr = static_cast<const std::complex<float>*>(buf.ptr);
    return std::vector<std::complex<float>>(ptr, ptr + buf.shape[0]);
}

py::bytes to_py_bytes(const std::vector<uint8_t>& data) {
    return py::bytes(reinterpret_cast<const char*>(data.data()), data.size());
}

py::dict message_to_dict(const WMBusMessage& msg) {
    py::dict out;
    out["mode"] = msg.mode;
    out["format"] = msg.format;
    out["frame"] = to_py_bytes(msg.frame);
    out["crc_ok"] = msg.crc_ok;
    out["level_db"] = msg.level_db;
    out["snr_db"] = msg.snr_db;
    out["offset_hz"] = msg.offset_hz;
    out["deviation_hz"] = msg.deviation_hz;
    out["chip_rate"] = msg.chip_rate;
    out["inverted"] = msg.inverted;
    out["time_s"] = msg.time_s;
    return out;
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_wmbus_decoder, m) {
    m.doc() = "wireless M-Bus demodulator";

    py::class_<WMBusDecoder>(m, "WMBusDecoder")
        .def(py::init([](double fs, double center_hz, py::function accept, py::object emit,
                         py::object confirm, double channel_hz) {
            std::function<bool(const std::vector<uint8_t>&)> accept_cpp =
                [accept](const std::vector<uint8_t>& header) {
                    py::gil_scoped_acquire gil;
                    return accept(to_py_bytes(header)).cast<bool>();
                };
            std::function<void(const WMBusMessage&)> emit_cpp;
            if (!emit.is_none()) {
                emit_cpp = [emit](const WMBusMessage& msg) {
                    py::gil_scoped_acquire gil;
                    emit(message_to_dict(msg));
                };
            }
            std::function<bool(const std::vector<uint8_t>&)> confirm_cpp;
            if (!confirm.is_none()) {
                confirm_cpp = [confirm](const std::vector<uint8_t>& frame) {
                    py::gil_scoped_acquire gil;
                    return confirm(to_py_bytes(frame)).cast<bool>();
                };
            }
            return new WMBusDecoder(fs, center_hz, accept_cpp, emit_cpp, confirm_cpp, channel_hz);
        }), py::arg("fs"), py::arg("center_hz"), py::arg("accept"), py::arg("emit") = py::none(),
        py::arg("confirm") = py::none(), py::arg("channel_hz") = WMBusDecoder::F_TC)
        .def("process", [](WMBusDecoder& self,
                           py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast> iq) {
            auto values = to_complex_vector(iq);
            py::gil_scoped_release release;
            self.process(values);
        })
        .def("flush", [](WMBusDecoder& self) {
            py::gil_scoped_release release;
            self.flush();
        })
        .def("start", &WMBusDecoder::start)
        .def("feed", [](WMBusDecoder& self,
                        py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast> iq) {
            auto values = to_complex_vector(iq);
            py::gil_scoped_release release;
            self.feed(values);
        })
        .def("wait", [](WMBusDecoder& self, double timeout_s) {
            py::gil_scoped_release release;
            self.wait(timeout_s);
        }, py::arg("timeout_s") = 5.0)
        .def("stop", [](WMBusDecoder& self) {
            py::gil_scoped_release release;
            self.stop();
        })
        .def("take", [](WMBusDecoder& self) {
            py::list out;
            for (const auto& msg : self.take()) out.append(message_to_dict(msg));
            return out;
        })
        .def("status", &WMBusDecoder::status)
        .def_property("count", &WMBusDecoder::count, &WMBusDecoder::set_count)
        .def_property("damaged", &WMBusDecoder::damaged, &WMBusDecoder::set_damaged)
        .def_property("others", &WMBusDecoder::others, &WMBusDecoder::set_others)
        .def_property("bursts", &WMBusDecoder::bursts, &WMBusDecoder::set_bursts)
        .def_property("unreadable", &WMBusDecoder::unreadable, &WMBusDecoder::set_unreadable)
        .def_property("dropped", &WMBusDecoder::dropped, &WMBusDecoder::set_dropped)
        .def_property_readonly("fs2", &WMBusDecoder::fs2)
        .def_property_readonly("offset_hz", &WMBusDecoder::offset_hz)
        .def_property_readonly("base", &WMBusDecoder::base)
        .def_property_readonly("burst_level_db", [](WMBusDecoder& self) -> py::object {
            const auto value = self.burst_level_db();
            return value ? py::object(py::float_(*value)) : py::object(py::none());
        })
        .def_property_readonly("burst_snr_db", [](WMBusDecoder& self) -> py::object {
            const auto value = self.burst_snr_db();
            return value ? py::object(py::float_(*value)) : py::object(py::none());
        })
        .def_property_readonly("burst_time_s", &WMBusDecoder::burst_time_s)
        .def_property_readonly("buf", [](WMBusDecoder& self) {
            const auto& values = self.buf();
            return py::array_t<std::complex<float>>(values.size(), values.data());
        });
}
