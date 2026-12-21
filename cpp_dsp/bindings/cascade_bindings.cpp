#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <pybind11/stl.h>

#include "cascade.h"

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

}  // namespace

PYBIND11_MODULE(sdr_dsp_cascade, m) {
    m.doc() = "FineMemory synchronous fine spectrum memory";

    py::class_<FineMemory>(m, "FineMemory")
        .def(py::init<int>(), py::arg("rows"))
        .def("push", [](FineMemory& self,
                        py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast> iq,
                        double fs, double center_hz, const std::string& window) {
            return self.push(to_complex_vector(iq), fs, center_hz, window);
        }, py::arg("iq"), py::arg("fs"), py::arg("center_hz"), py::arg("window") = "Blackman-Harris")
        .def("state", &FineMemory::state)
        .def("bin_hz", &FineMemory::bin_hz)
        .def("megabytes", &FineMemory::megabytes)
        .def("render", [](FineMemory& self, int64_t seq, double f_lo, double f_hi, int ncols,
                          double rbw_hz) -> py::object {
            auto line = self.render(seq, f_lo, f_hi, ncols, rbw_hz);
            if (!line) return py::none();
            return py::array_t<float>(line->size(), line->data());
        })
        .def("wait", &FineMemory::wait)
        .def("clear", &FineMemory::clear)
        .def("close", &FineMemory::close)
        .def_property_readonly("n", &FineMemory::n)
        .def_property_readonly("dropped", &FineMemory::dropped)
        .def_property_readonly("last_ms", &FineMemory::last_ms)
        .def_property_readonly("error", &FineMemory::error);

    m.def("memory_bins", &memory_bins);
}
