#include "openacelp_adapter.h"

#include "openacelp.h"

#include <new>

struct OpenACELPDecoder {
    oa_dec_t state;
};

extern "C" OpenACELPDecoder* openacelp_decoder_create(void) {
    auto* decoder = new (std::nothrow) OpenACELPDecoder;
    if (decoder == nullptr) return nullptr;
    oa_dec_init(&decoder->state, &oa_tables_tetra);
    return decoder;
}

extern "C" void openacelp_decoder_destroy(OpenACELPDecoder* decoder) {
    delete decoder;
}

extern "C" int openacelp_decoder_decode(OpenACELPDecoder* decoder,
                                         const uint8_t* bits,
                                         int bfi,
                                         int16_t* pcm) {
    if (decoder == nullptr || bits == nullptr || pcm == nullptr) return 0;
    oa_dec_frame(&decoder->state, bits, bfi, pcm);
    return 1;
}
