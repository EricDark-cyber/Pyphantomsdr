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
        .def(py::init<int, bool>(), py::arg("rows"), py::arg("threaded") = false)
        .def("push", [](FineMemory& self,
                        py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast> iq,
                        double fs, double center_hz, const std::string& window) {
            auto values = to_complex_vector(iq);
            py::gil_scoped_release release;
            return self.push(values, fs, center_hz, window);
        }, py::arg("iq"), py::arg("fs"), py::arg("center_hz"), py::arg("window") = "Blackman-Harris")
        .def("compute_now", [](FineMemory& self, int64_t seq,
                               py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast> iq,
                               double fs, double center_hz, const std::string& window) {
            auto values = to_complex_vector(iq);
            py::gil_scoped_release release;
            self.compute_now(seq, values, fs, center_hz, window);
        })
        .def("set_compute_callback", [](FineMemory& self, py::function callback) {
            self.set_compute_callback(
                [callback](int64_t seq, const std::vector<std::complex<float>>& iq, double fs, double center_hz,
                           const std::string& window) {
                    py::gil_scoped_acquire gil;
                    py::array_t<std::complex<float>> array(iq.size(), iq.data());
                    callback(seq, array, fs, center_hz, window);
                });
        })
        .def("state", &FineMemory::state)
        .def("bin_hz", &FineMemory::bin_hz)
        .def("megabytes", &FineMemory::megabytes)
        .def("render", [](FineMemory& self, int64_t seq, double f_lo, double f_hi, int ncols,
                          double rbw_hz) -> py::object {
            std::optional<std::vector<float>> line;
            {
                py::gil_scoped_release release;
                line = self.render(seq, f_lo, f_hi, ncols, rbw_hz);
            }
            if (!line) return py::none();
            return py::array_t<float>(line->size(), line->data());
        })
        .def("wait", [](FineMemory& self, double timeout_s) {
            py::gil_scoped_release release;
            self.wait(timeout_s);
        }, py::arg("timeout_s") = 5.0)
        .def("waiting", &FineMemory::waiting)
        .def("clear", &FineMemory::clear)
        .def("close", [](FineMemory& self) {
            py::gil_scoped_release release;
            self.close();
        })
        .def_property_readonly("n", &FineMemory::n)
        .def_property_readonly("dropped", &FineMemory::dropped)
        .def_property_readonly("last_ms", &FineMemory::last_ms)
        .def_property_readonly("error", &FineMemory::error);

    m.def("memory_bins", &memory_bins);
}
