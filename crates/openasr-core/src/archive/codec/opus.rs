use super::{ArchiveError, FRAME, Result};
use libopus_sys as opus;

pub(super) struct Encoder(*mut opus::OpusEncoder);

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: the encoder is uniquely owned and destroyed exactly once.
        unsafe { opus::opus_encoder_destroy(self.0) };
    }
}

fn check(code: i32) -> Result<()> {
    if code < 0 {
        return Err(ArchiveError::Codec(format!("Opus encoder error {code}")));
    }
    Ok(())
}

impl Encoder {
    pub(super) fn new(kbps: u32, dtx: bool) -> Result<Self> {
        let mut error = 0;
        // SAFETY: mono VOIP at a supported rate, writable error pointer.
        let ptr = unsafe {
            opus::opus_encoder_create(16000, 1, opus::OPUS_APPLICATION_VOIP as i32, &mut error)
        };
        if ptr.is_null() {
            return Err(ArchiveError::Codec(format!(
                "Opus initialization error {error}"
            )));
        }
        let encoder = Self(ptr);
        for (request, value) in [
            (opus::OPUS_SET_BITRATE_REQUEST, kbps as i32 * 1000),
            (opus::OPUS_SET_VBR_REQUEST, 1),
            (
                opus::OPUS_SET_SIGNAL_REQUEST,
                opus::OPUS_SIGNAL_VOICE as i32,
            ),
            (opus::OPUS_SET_DTX_REQUEST, i32::from(dtx)),
        ] {
            // SAFETY: these four controls take one opus_int32 on a live encoder.
            check(unsafe { opus::opus_encoder_ctl(encoder.0, request as i32, value) })?;
        }
        Ok(encoder)
    }

    fn set_complexity(&self, complexity: i32) -> Result<()> {
        // SAFETY: SET_COMPLEXITY takes a single opus_int32 in 0..=10.
        check(unsafe {
            opus::opus_encoder_ctl(self.0, opus::OPUS_SET_COMPLEXITY_REQUEST as i32, complexity)
        })
    }

    pub(super) fn recording(kbps: u32, dtx: bool, reduced_complexity: bool) -> Result<Self> {
        let encoder = Self::new(kbps, dtx)?;
        if reduced_complexity {
            encoder.set_complexity(0)?;
        }
        Ok(encoder)
    }

    pub(super) fn detector(reduced_complexity: bool) -> Result<Self> {
        let encoder = Self::new(20, true)?;
        // In bundled libopus, below complexity 7 voice-mode DTX uses the
        // SILK multi-band noise estimator rather than general audio activity.
        // This setting applies only to the detector, never to stored audio.
        // The default 20 kbps voice-gated profile uses complexity 0;
        // bypass modes keep complexity 5.
        encoder.set_complexity(if reduced_complexity { 0 } else { 5 })?;
        Ok(encoder)
    }

    #[cfg(test)]
    pub(super) fn complexity(&self) -> Result<i32> {
        let mut complexity = 0i32;
        // SAFETY: GET_COMPLEXITY writes one opus_int32.
        check(unsafe {
            opus::opus_encoder_ctl(
                self.0,
                opus::OPUS_GET_COMPLEXITY_REQUEST as i32,
                &raw mut complexity,
            )
        })?;
        Ok(complexity)
    }

    pub(super) fn delay(&mut self) -> Result<u16> {
        let mut delay = 0i32;
        // SAFETY: GET_LOOKAHEAD writes one opus_int32 to the supplied pointer.
        check(unsafe {
            opus::opus_encoder_ctl(
                self.0,
                opus::OPUS_GET_LOOKAHEAD_REQUEST as i32,
                &raw mut delay,
            )
        })?;
        if !(1..FRAME as i32).contains(&delay) {
            return Err(ArchiveError::Invalid("unexpected Opus lookahead"));
        }
        Ok(delay as u16)
    }

    pub(super) fn encode<'a>(
        &mut self,
        pcm: &[i16; FRAME],
        packet: &'a mut [u8; 1276],
    ) -> Result<&'a [u8]> {
        // SAFETY: one complete 20 ms mono frame, writable output of the stated size.
        let n = unsafe {
            opus::opus_encode(
                self.0,
                pcm.as_ptr(),
                FRAME as i32,
                packet.as_mut_ptr(),
                packet.len() as i32,
            )
        };
        check(n)?;
        packet
            .get(..n as usize)
            .filter(|p| !p.is_empty())
            .ok_or(ArchiveError::Invalid("invalid Opus packet length"))
    }

    pub(super) fn speech(&mut self, pcm: &[i16; FRAME]) -> Result<bool> {
        self.encode(pcm, &mut [0; 1276])?;
        let mut inactive = 0i32;
        // SAFETY: GET_IN_DTX writes one opus_int32. Unlike packet size, this
        // reports sustained inactivity even on periodic comfort-noise updates.
        check(unsafe {
            opus::opus_encoder_ctl(
                self.0,
                opus::OPUS_GET_IN_DTX_REQUEST as i32,
                &raw mut inactive,
            )
        })?;
        Ok(inactive == 0)
    }
}

pub(super) struct Decoder(*mut opus::OpusDecoder);

impl Decoder {
    pub(super) fn new() -> Result<Self> {
        let mut error = 0;
        // SAFETY: supported mono output rate and a writable error pointer.
        let ptr = unsafe { opus::opus_decoder_create(16000, 1, &mut error) };
        if ptr.is_null() {
            return Err(ArchiveError::Codec(format!("Opus decoder error {error}")));
        }
        Ok(Self(ptr))
    }

    pub(super) fn frame(&mut self, packet: &[u8]) -> Option<[i16; FRAME]> {
        let mut pcm = [0; FRAME];
        // SAFETY: the caller passes a complete packet of 1..=1276 bytes;
        // one channel, FRAME writable samples, exclusive live decoder.
        let n = unsafe {
            opus::opus_decode(
                self.0,
                packet.as_ptr(),
                packet.len() as i32,
                pcm.as_mut_ptr(),
                FRAME as i32,
                0,
            )
        };
        (n == FRAME as i32).then_some(pcm)
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: unique ownership of a decoder returned by opus_decoder_create.
        unsafe { opus::opus_decoder_destroy(self.0) };
    }
}
