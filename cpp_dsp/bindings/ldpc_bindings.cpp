#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "ldpc_decoder.h"

namespace py = pybind11;
using namespace sdr_dsp;

PYBIND11_MODULE(sdr_dsp_ldpc, m) {
    m.doc() = "LDPC(174,91) decoder for FT8";

    py::class_<LDPCDecoder>(m, "LDPCDecoder")
        .def(py::init<>())
        .def("decode", [](LDPCDecoder& self, py::array_t<double> llr, int iters) {
            // llr: (B, 174) numpy array
            py::buffer_info buf = llr.request();
            if (buf.ndim != 2 || buf.shape[1] != LDPCDecoder::N) {
                throw std::runtime_error("Expected (B, 174) array");
            }
            size_t B = buf.shape[0];
            const double* ptr = static_cast<const double*>(buf.ptr);

            std::vector<std::array<double, LDPCDecoder::N>> batch(B);
            for (size_t b = 0; b < B; ++b) {
                for (int n = 0; n < LDPCDecoder::N; ++n) {
                    batch[b][n] = ptr[b * LDPCDecoder::N + n];
                }
            }

            std::pair<std::vector<bool>, std::vector<std::array<uint8_t, LDPCDecoder::N>>> result;
            {
                py::gil_scoped_release release;
                result = self.decode(batch, iters);
            }
            auto& done = result.first;
            auto& bits = result.second;

            // Convert to numpy arrays
            auto done_array = py::array_t<bool>(B);
            auto bits_array = py::array_t<uint8_t>({B, (size_t)LDPCDecoder::N});
            bool* done_ptr = static_cast<bool*>(done_array.mutable_data());
            uint8_t* bits_ptr = static_cast<uint8_t*>(bits_array.mutable_data());

            for (size_t b = 0; b < B; ++b) {
                done_ptr[b] = done[b];
                for (int n = 0; n < LDPCDecoder::N; ++n) {
                    bits_ptr[b * LDPCDecoder::N + n] = bits[b][n];
                }
            }

            return py::make_tuple(done_array, bits_array);
        }, py::arg("llr"), py::arg("iters") = 30)
        .def("decode_single", [](LDPCDecoder& self, py::array_t<double> llr, int iters) {
            py::buffer_info buf = llr.request();
            if (buf.ndim != 1 || buf.shape[0] != LDPCDecoder::N) {
                throw std::runtime_error("Expected (174,) array");
            }
            std::array<double, LDPCDecoder::N> arr;
            const double* ptr = static_cast<const double*>(buf.ptr);
            for (int n = 0; n < LDPCDecoder::N; ++n) {
                arr[n] = ptr[n];
            }

            std::vector<uint8_t> result;
            {
                py::gil_scoped_release release;
                result = self.decode_single(arr, iters);
            }
            if (result.empty()) {
                return py::array_t<uint8_t>();
            }
            auto out = py::array_t<uint8_t>(LDPCDecoder::N);
            uint8_t* ptr_out = static_cast<uint8_t*>(out.mutable_data());
            for (int n = 0; n < LDPCDecoder::N; ++n) {
                ptr_out[n] = result[n];
            }
            return out;
        }, py::arg("llr"), py::arg("iters") = 100)
        .def("check", [](LDPCDecoder& self, py::array_t<uint8_t> bits) {
            py::buffer_info buf = bits.request();
            if (buf.ndim != 1 || buf.shape[0] < LDPCDecoder::N) {
                return false;
            }
            std::array<uint8_t, LDPCDecoder::N> arr;
            const uint8_t* ptr = static_cast<const uint8_t*>(buf.ptr);
            for (int n = 0; n < LDPCDecoder::N; ++n) {
                arr[n] = ptr[n];
            }
            return self.check(arr);
        });

    m.def("build_H", &LDPCDecoder::build_H);
}
