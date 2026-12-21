#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sdr_dsp {

struct StrippedFrame {
    std::vector<uint8_t> frame;
    bool ok = false;
};

uint16_t wmbus_crc16(const std::vector<uint8_t>& data);
int wmbus_length_a(int L);
std::vector<uint8_t> wmbus_add_crc_a(const std::vector<uint8_t>& frame);
std::vector<uint8_t> wmbus_add_crc_b(const std::vector<uint8_t>& frame);
StrippedFrame wmbus_strip_crc_a(const std::vector<uint8_t>& raw);
StrippedFrame wmbus_strip_crc_b(const std::vector<uint8_t>& raw);
std::vector<uint8_t> wmbus_manufacturer_code(const std::string& letters);
std::vector<uint8_t> wmbus_build_frame(const std::string& manufacturer, const std::vector<uint8_t>& address,
                                       const std::vector<uint8_t>& payload, uint8_t c_field = 0x44);
std::vector<uint8_t> wmbus_encode_3of6(const std::vector<uint8_t>& data);
std::vector<uint8_t> wmbus_chips_t1(const std::vector<uint8_t>& frame, int preamble = 19);
std::vector<uint8_t> wmbus_chips_c1(const std::vector<uint8_t>& frame, const std::string& fmt = "A",
                                    int preamble = 16);
std::optional<std::vector<uint8_t>> wmbus_read_t1(const std::vector<double>& chips, size_t start, size_t nbytes);
std::optional<std::vector<uint8_t>> wmbus_read_c1(const std::vector<double>& chips, size_t start, size_t nbytes);
std::vector<std::pair<size_t, double>> wmbus_find_sync(const std::vector<double>& soft);

}  // namespace sdr_dsp
