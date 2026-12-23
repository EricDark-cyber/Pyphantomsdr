#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include "tetra_demod.h"
#include "tetra_channel.h"
#include "tetra_control.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

py::object optional_int(const std::optional<int>& value) {
    if (value) return py::int_(*value);
    return py::none();
}

py::dict cell_to_dict(const TetraCellInfo& cell) {
    py::dict out;
    out["system_code"] = cell.system_code;
    out["colour"] = cell.colour;
    out["timeslot"] = cell.timeslot;
    out["frame"] = cell.frame;
    out["multiframe"] = cell.multiframe;
    out["sharing_mode"] = cell.sharing_mode;
    out["ts_reserved_frames"] = cell.ts_reserved_frames;
    out["uplane_dtx"] = cell.uplane_dtx;
    out["frame18_extension"] = cell.frame18_extension;
    out["mcc"] = cell.mcc;
    out["mnc"] = cell.mnc;
    out["neighbour_cell_broadcast"] = cell.neighbour_cell_broadcast;
    out["cell_service_level"] = cell.cell_service_level;
    out["late_entry_info"] = cell.late_entry_info;
    out["corrected"] = cell.corrected;
    return out;
}

py::dict pdu_to_dict(const TetraPduInfo& pdu) {
    py::dict out;
    out["kind"] = pdu.kind;
    out["slot"] = pdu.slot;
    out["bits"] = pdu.bits;
    return out;
}

py::array_t<int8_t> bits_to_array(const std::vector<int8_t>& bits) {
    py::array_t<int8_t> out(bits.size());
    auto* ptr = static_cast<int8_t*>(out.mutable_data());
    std::copy(bits.begin(), bits.end(), ptr);
    return out;
}

py::array_t<float> soft_to_array(const std::vector<float>& values) {
    py::array_t<float> out(values.size());
    auto* ptr = static_cast<float*>(out.mutable_data());
    std::copy(values.begin(), values.end(), ptr);
    return out;
}

py::array_t<uint8_t> speech_bits_to_array(const std::vector<uint8_t>& bits) {
    py::array_t<uint8_t> out(bits.size());
    auto* ptr = static_cast<uint8_t*>(out.mutable_data());
    std::copy(bits.begin(), bits.end(), ptr);
    return out;
}

py::dict speech_frame_to_dict(const TetraSpeechFrame& frame) {
    py::dict out;
    out["bits"] = speech_bits_to_array(frame.bits);
    out["bfi"] = !frame.crc_ok;
    out["crc_ok"] = frame.crc_ok;
    out["index"] = frame.index;
    return out;
}

std::vector<double> to_double_vector(
    py::array_t<double, py::array::c_style | py::array::forcecast> values) {
    const auto info = values.request();
    if (info.ndim != 1) throw std::runtime_error("Expected a 1D array");
    const double* ptr = static_cast<const double*>(info.ptr);
    return std::vector<double>(ptr, ptr + info.shape[0]);
}

py::dict burst_to_dict(const TetraBurst& burst) {
    py::dict out;
    out["kind"] = burst.kind;
    out["slot"] = burst.slot;
    out["start"] = burst.start;
    out["bsch_valid"] = burst.bsch_valid;
    out["bits"] = bits_to_array(burst.bits);
    out["soft"] = burst.soft.empty() ? py::object(py::none()) : py::object(soft_to_array(burst.soft));
    out["cell"] = burst.cell ? py::object(cell_to_dict(*burst.cell)) : py::object(py::dict());
    out["frame"] = burst.frame ? py::object(py::int_(*burst.frame)) : py::object(py::none());
    out["multiframe"] = burst.multiframe ? py::object(py::int_(*burst.multiframe)) : py::object(py::none());
    return out;
}

std::vector<std::complex<float>> to_complex_vector(
    py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast> values) {
    const auto info = values.request();
    if (info.ndim != 1) throw std::runtime_error("Expected a 1D complex64 array");
    const auto* ptr = static_cast<const std::complex<float>*>(info.ptr);
    return std::vector<std::complex<float>>(ptr, ptr + info.shape[0]);
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_tetra, m) {
    m.doc() = "TETRA π/4-DQPSK demodulator, BSCH and TCH/S decoders";

    m.def("decode_tch_slot_cpp", [](py::array_t<double, py::array::c_style | py::array::forcecast> values, bool soft) {
        const auto frames = decode_tch_slot(to_double_vector(values), soft);
        py::list out;
        for (const auto& frame : frames) out.append(speech_frame_to_dict(frame));
        return out;
    }, py::arg("type4"), py::arg("soft") = false);
    m.def("decode_tch_half_cpp", [](py::array_t<double, py::array::c_style | py::array::forcecast> values, bool soft) {
        return speech_frame_to_dict(decode_tch_half(to_double_vector(values), soft));
    }, py::arg("type4"), py::arg("soft") = false);
    m.def("decode_control_block_cpp", [](py::array_t<int8_t, py::array::c_style | py::array::forcecast> values,
                                          int mcc, int mnc, int colour, bool paired) -> py::object {
        const auto info = values.request();
        if (info.ndim != 1) throw std::runtime_error("Expected a 1D array");
        const auto* ptr = static_cast<const int8_t*>(info.ptr);
        const std::vector<int8_t> raw(ptr, ptr + info.shape[0]);
        const auto decoded = decode_tetra_control_block(raw, mcc, mnc, colour, paired);
        if (!decoded) return py::none();
        return py::object(bits_to_array(*decoded));
    }, py::arg("raw"), py::arg("mcc"), py::arg("mnc"), py::arg("colour"), py::arg("paired") = false);

    py::class_<TetraDemod>(m, "TetraDemod")
        .def(py::init([](double fs, py::object bits_cb, py::object status_cb) {
            TetraDemod::BitsCallback bits_fn;
            TetraDemod::StatusCallback status_fn;
            if (!bits_cb.is_none()) {
                bits_fn = [bits_cb](const std::vector<int8_t>& bits) {
                    py::gil_scoped_acquire gil;
                    bits_cb(bits_to_array(bits));
                };
            }
            if (!status_cb.is_none()) {
                status_fn = [status_cb](const std::string& message) {
                    py::gil_scoped_acquire gil;
                    status_cb(message);
                };
            }
            return new TetraDemod(fs, std::move(bits_fn), std::move(status_fn));
        }), py::arg("fs"), py::arg("bits_cb") = py::none(), py::arg("status_cb") = py::none())
        .def("process", [](TetraDemod& self,
                           py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast> z) {
            auto values = to_complex_vector(z);
            {
                py::gil_scoped_release release;
                self.process(values);
            }
            return py::list();
        })
        .def("process", [](TetraDemod& self, py::array_t<float> z) {
            const auto info = z.request();
            if (info.ndim != 1) throw std::runtime_error("Expected a 1D array");
            const float* ptr = static_cast<const float*>(info.ptr);
            const size_t count = info.shape[0] / 2;
            std::vector<std::complex<float>> values;
            values.reserve(count);
            for (size_t i = 0; i < count; ++i) values.emplace_back(ptr[2 * i], ptr[2 * i + 1]);
            {
                py::gil_scoped_release release;
                self.process(values);
            }
            return py::list();
        })
        .def("reset", &TetraDemod::reset)
        .def("set_timeslot", &TetraDemod::set_timeslot)
        .def("status", &TetraDemod::status)
        .def("burst_rates", &TetraDemod::burst_rates)
        .def("get_last_burst", [](TetraDemod& self) { return bits_to_array(self.get_last_burst()); })
        .def("take_bursts", [](TetraDemod& self) {
            py::list out;
            for (const auto& burst : self.take_bursts()) out.append(burst_to_dict(burst));
            return out;
        })
        .def_property_readonly("fs", &TetraDemod::fs)
        .def_property_readonly("sps", &TetraDemod::sps)
        .def_property_readonly("locked", &TetraDemod::locked)
        .def_property_readonly("quality", &TetraDemod::quality)
        .def_property_readonly("freq_error_hz", &TetraDemod::freq_error_hz)
        .def_property_readonly("slot_phase", [](TetraDemod& self) { return optional_int(self.slot_phase()); })
        .def_property_readonly("counts", &TetraDemod::counts)
        .def_property_readonly("slot_counts", &TetraDemod::slot_counts)
        .def_property_readonly("current_slot", [](TetraDemod& self) { return optional_int(self.current_slot()); })
        .def_property_readonly("last_pdu", [](TetraDemod& self) -> py::object {
            const auto value = self.last_pdu();
            return value ? py::object(pdu_to_dict(*value)) : py::object(py::none());
        })
        .def_property_readonly("burst_index", &TetraDemod::burst_index)
        .def_property_readonly("bsch_ok", &TetraDemod::bsch_ok)
        .def_property_readonly("bsch_bad", &TetraDemod::bsch_bad)
        .def_property_readonly("cell", [](TetraDemod& self) -> py::object {
            const auto value = self.cell();
            return value ? py::object(cell_to_dict(*value)) : py::object(py::dict());
        })
        .def_property_readonly("timeslot", [](TetraDemod& self) { return optional_int(self.timeslot()); })
        .def_property_readonly("frame", [](TetraDemod& self) { return optional_int(self.frame()); })
        .def_property_readonly("multiframe", [](TetraDemod& self) { return optional_int(self.multiframe()); })
        .def_property_readonly("timeslot_filter", &TetraDemod::timeslot_filter)
        .def_property_readonly("missed", &TetraDemod::missed)
        .def_property_readonly("messages", &TetraDemod::messages)
        .def_property_readonly("history", &TetraDemod::history)
        .def_property_readonly("points", [](TetraDemod& self) {
            const auto values = self.points();
            py::array_t<std::complex<float>> out(values.size());
            std::copy(values.begin(), values.end(), static_cast<std::complex<float>*>(out.mutable_data()));
            return out;
        });
}
