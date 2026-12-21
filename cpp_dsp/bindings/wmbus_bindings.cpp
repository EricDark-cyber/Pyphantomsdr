#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "wmbus.h"

namespace py = pybind11;
using namespace sdr_dsp;

namespace {

std::vector<uint8_t> to_bytes(py::bytes data) {
    std::string value = data;
    return std::vector<uint8_t>(value.begin(), value.end());
}

py::bytes to_py_bytes(const std::vector<uint8_t>& data) {
    return py::bytes(reinterpret_cast<const char*>(data.data()), data.size());
}

py::array_t<uint8_t> to_u8_array(const std::vector<uint8_t>& data) {
    return py::array_t<uint8_t>(data.size(), data.data());
}

std::vector<double> to_doubles(py::array_t<double> values) {
    py::buffer_info buf = values.request();
    if (buf.ndim != 1) throw std::runtime_error("Expected a 1D float64 array");
    const double* ptr = static_cast<const double*>(buf.ptr);
    return std::vector<double>(ptr, ptr + buf.shape[0]);
}

py::object stripped_object(const StrippedFrame& stripped) {
    return py::make_tuple(to_py_bytes(stripped.frame), stripped.ok);
}

}  // namespace

PYBIND11_MODULE(sdr_dsp_wmbus, m) {
    m.doc() = "wireless M-Bus utilities";

    m.def("crc16", [](py::buffer data) {
        py::buffer_info info = data.request();
        const uint8_t* ptr = static_cast<const uint8_t*>(info.ptr);
        return wmbus_crc16(std::vector<uint8_t>(ptr, ptr + info.size));
    });
    m.def("length_a", &wmbus_length_a);
    m.def("add_crc_a", [](py::bytes frame) { return to_py_bytes(wmbus_add_crc_a(to_bytes(frame))); });
    m.def("add_crc_b", [](py::bytes frame) { return to_py_bytes(wmbus_add_crc_b(to_bytes(frame))); });
    m.def("strip_crc_a", [](py::bytes raw) { return stripped_object(wmbus_strip_crc_a(to_bytes(raw))); });
    m.def("strip_crc_b", [](py::bytes raw) { return stripped_object(wmbus_strip_crc_b(to_bytes(raw))); });
    m.def("manufacturer_code", [](const std::string& letters) {
        return to_py_bytes(wmbus_manufacturer_code(letters));
    });
    m.def("build_frame", [](const std::string& manufacturer, py::bytes address, py::bytes payload, uint8_t c_field) {
        return to_py_bytes(wmbus_build_frame(manufacturer, to_bytes(address), to_bytes(payload), c_field));
    }, py::arg("manufacturer"), py::arg("address"), py::arg("payload"), py::arg("c_field") = 0x44);
    m.def("encode_3of6", [](py::bytes data) { return to_u8_array(wmbus_encode_3of6(to_bytes(data))); });
    m.def("chips_t1", [](py::bytes frame, int preamble) {
        return to_u8_array(wmbus_chips_t1(to_bytes(frame), preamble));
    }, py::arg("frame"), py::arg("preamble") = 19);
    m.def("chips_c1", [](py::bytes frame, const std::string& fmt, int preamble) {
        return to_u8_array(wmbus_chips_c1(to_bytes(frame), fmt, preamble));
    }, py::arg("frame"), py::arg("fmt") = "A", py::arg("preamble") = 16);
    m.def("read_t1", [](py::array_t<double> chips, size_t start, size_t nbytes) -> py::object {
        auto out = wmbus_read_t1(to_doubles(chips), start, nbytes);
        if (!out) return py::none();
        return to_py_bytes(*out);
    });
    m.def("read_c1", [](py::array_t<double> chips, size_t start, size_t nbytes) -> py::object {
        auto out = wmbus_read_c1(to_doubles(chips), start, nbytes);
        if (!out) return py::none();
        return to_py_bytes(*out);
    });
    m.def("find_sync", [](py::array_t<double> soft) {
        py::list out;
        for (const auto& item : wmbus_find_sync(to_doubles(soft))) {
            out.append(py::make_tuple(item.first, item.second));
        }
        return out;
    });
}
