#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OpenACELPDecoder OpenACELPDecoder;

OpenACELPDecoder* openacelp_decoder_create(void);
void openacelp_decoder_destroy(OpenACELPDecoder* decoder);
int openacelp_decoder_decode(OpenACELPDecoder* decoder,
                             const uint8_t* bits,
                             int bfi,
                             int16_t* pcm);

#ifdef __cplusplus
}
#endif
