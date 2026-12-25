use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};

use super::{
    ArchiveError, FRAME, MAX_SECONDS, Result,
    opus::{Decoder, Encoder},
};

const TAGS: &[u8] = b"OpusTags\x07\0\0\0OpenASR\0\0\0\0";
const PAGE_FRAMES: usize = 25;
const TICKS: u64 = FRAME as u64 * 3;

fn head(skip: u16) -> [u8; 19] {
    let mut bytes = *b"OpusHead\x01\x01\0\0\x80\x3e\0\0\0\0\0";
    bytes[10..12].copy_from_slice(&skip.to_le_bytes());
    bytes
}

// Ogg uses the non-reflected CRC-32 polynomial with initial and final XOR 0.
fn crc(bytes: &[u8]) -> u32 {
    let mut value = 0u32;
    for byte in bytes {
        value ^= u32::from(*byte) << 24;
        for _ in 0..8 {
            value = if value >> 31 == 0 {
                value << 1
            } else {
                (value << 1) ^ 0x04c11db7
            };
        }
    }
    value
}

pub(super) struct Stream<W> {
    output: W,
    encoder: Encoder,
    serial: [u8; 4],
    sequence: u32,
    skip: u16,
    samples: u64,
    packets: usize,
    lacing: Vec<u8>,
    data: Vec<u8>,
}

impl<W: Write> Stream<W> {
    pub(super) fn new(output: W, mut encoder: Encoder) -> Result<Self> {
        let mut serial = [0; 4];
        getrandom::fill(&mut serial).map_err(|e| ArchiveError::Codec(e.to_string()))?;
        let skip = encoder.delay()? * 3;
        let mut stream = Self {
            output,
            encoder,
            serial,
            sequence: 0,
            skip,
            samples: 0,
            packets: 0,
            lacing: Vec::new(),
            data: Vec::new(),
        };
        stream.append(&head(skip));
        stream.page(2, 0)?;
        stream.append(TAGS);
        stream.page(0, 0)?;
        Ok(stream)
    }

    pub(super) fn at_page_boundary(&self) -> bool {
        self.packets == 0
    }
    pub(super) fn output_mut(&mut self) -> &mut W {
        &mut self.output
    }

    #[cfg(test)]
    pub(super) fn encoder_complexity(&self) -> Result<i32> {
        self.encoder.complexity()
    }

    fn append(&mut self, packet: &[u8]) {
        // At most 25 packets of <= 1276 bytes: no continued pages.
        self.lacing
            .extend(std::iter::repeat_n(255, packet.len() / 255));
        self.lacing.push((packet.len() % 255) as u8);
        self.data.extend_from_slice(packet);
        self.packets += 1;
    }

    fn page(&mut self, flags: u8, granule: u64) -> Result<()> {
        let mut page = Vec::from(*b"OggS\0");
        page.push(flags);
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&self.serial);
        page.extend_from_slice(&self.sequence.to_le_bytes());
        page.extend_from_slice(&[0; 4]);
        page.push(self.lacing.len() as u8);
        page.append(&mut self.lacing);
        page.append(&mut self.data);
        let checksum = crc(&page);
        page[22..26].copy_from_slice(&checksum.to_le_bytes());
        self.output.write_all(&page)?;
        self.output.flush()?;
        self.sequence += 1;
        self.packets = 0;
        Ok(())
    }

    pub(super) fn push(&mut self, frame: &[i16; FRAME], valid: usize) -> Result<()> {
        let mut packet = [0; 1276];
        self.append_encoded(frame, &mut packet)?;
        self.samples += valid as u64;
        if self.packets == PAGE_FRAMES && valid == FRAME {
            self.page(0, self.samples * 3)?;
        }
        Ok(())
    }

    fn append_encoded(&mut self, frame: &[i16; FRAME], buffer: &mut [u8; 1276]) -> Result<()> {
        let packet = self.encoder.encode(frame, buffer)?;
        self.append(packet);
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<W> {
        // Pre-skip is in 48 kHz ticks. Only add a drain packet if padding
        // in the final frame did not already cover the encoder lookahead.
        let end = self.samples * 3 + u64::from(self.skip);
        if end > self.samples.div_ceil(FRAME as u64) * TICKS {
            if self.packets == PAGE_FRAMES {
                self.page(0, self.samples.div_ceil(FRAME as u64) * TICKS)?;
            }
            self.append_encoded(&[0; FRAME], &mut [0; 1276])?;
        }
        self.page(4, end)?;
        Ok(self.output)
    }
}

fn read_page(reader: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let mut page = vec![0; 27];
    reader.read_exact(&mut page)?;
    let body = 27 + page[26] as usize;
    page.resize(body, 0);
    reader.read_exact(&mut page[27..])?;
    let len = page[27..].iter().map(|&n| n as usize).sum::<usize>();
    page.resize(body + len, 0);
    reader.read_exact(&mut page[body..])?;
    Ok(page)
}

// One drain packet and two header pages. Each full audio page carries
// 25 packets, each bounded by 1276 bytes plus up to six lacing bytes.
const MAX_FRAMES: u64 = MAX_SECONDS as u64 * 50;
const MAX_PAGES: u32 = 3 + MAX_FRAMES as u32 / PAGE_FRAMES as u32;
const MAX_BYTES: u64 = (MAX_FRAMES + 1) * 1282 + MAX_PAGES as u64 * 27 + 64;

fn decode_packets(
    decoder: &mut Decoder,
    lacing: &[u8],
    mut data: &[u8],
    mut pcm: Option<&mut Vec<i16>>,
) -> Option<u64> {
    let mut len = 0;
    let mut count = 0;
    for &size in lacing {
        len += size as usize;
        if size != 255 {
            if !(1..=1276).contains(&len) || count == PAGE_FRAMES as u64 {
                return None;
            }
            let frame = decoder.frame(data.get(..len)?)?;
            if let Some(samples) = pcm.as_deref_mut() {
                samples.extend_from_slice(&frame);
            }
            data = &data[len..];
            count += 1;
            len = 0;
        }
    }
    (len == 0 && count > 0).then_some(count)
}

enum Scan<'a> {
    Headers,
    Recover,
    // A missing sink discards each decoded frame, never relaxing validation.
    Strict(Option<&'a mut Vec<i16>>),
}

pub(super) fn recover(file: &mut File) -> Result<u64> {
    scan(file, Scan::Recover)
}

pub(crate) fn validated_sample_count(file: &mut File) -> Result<u64> {
    scan(file, Scan::Strict(None))
}

pub(super) fn decode_clip(file: &mut File) -> Result<Vec<i16>> {
    let mut samples = Vec::new();
    scan(file, Scan::Strict(Some(&mut samples)))?;
    Ok(samples)
}

// Only an exact prefix of complete, validated header pages is disposable.
pub(crate) fn header_only(file: &mut File) -> Result<bool> {
    let size = file.metadata()?.len();
    if size != 28 + 19 && size != 28 + 19 + 28 + TAGS.len() as u64 {
        return Ok(false);
    }
    Ok(scan(file, Scan::Headers)? == size)
}

// Strict reads require a sealed stream. Recovery uses the same decoder but
// discards PCM immediately and rewrites only the last complete valid page.
fn scan(file: &mut File, mut mode: Scan<'_>) -> Result<u64> {
    let headers_only = matches!(mode, Scan::Headers);
    let size = file.metadata()?.len();
    if size > MAX_BYTES {
        return Err(ArchiveError::Invalid("clip size"));
    }
    let mut decoder = Decoder::new()?;
    file.rewind()?;
    let mut reader = BufReader::new(&mut *file);
    let mut serial = [0; 4];
    let mut skip = 0u64;
    let mut granule = 0u64;
    let mut length = 0u64;
    let mut last = Vec::new();
    for seq in 0..if headers_only { 2 } else { MAX_PAGES } {
        let mut page = match read_page(&mut reader) {
            Ok(page) => page,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        let checksum = [page[22], page[23], page[24], page[25]];
        page[22..26].fill(0);
        if page[..5] != *b"OggS\0"
            || page[18..22] != seq.to_le_bytes()
            || crc(&page).to_le_bytes() != checksum
        {
            break;
        }
        let body = 27 + page[26] as usize;
        let data = &page[body..];
        let flags = page[5];
        let pos = u64::from_le_bytes(
            page[6..14]
                .try_into()
                .map_err(|_| ArchiveError::Invalid("invalid Ogg position"))?,
        );
        if seq == 0 {
            if data.len() != 19 || flags != 2 || pos != 0 || body != 28 {
                break;
            }
            let delay = u16::from_le_bytes([data[10], data[11]]);
            if data != head(delay) || delay == 0 || delay % 3 != 0 || u64::from(delay) >= TICKS {
                break;
            }
            skip = u64::from(delay);
            serial.copy_from_slice(&page[14..18]);
        } else if page[14..18] != serial {
            break;
        } else if seq == 1 {
            if flags != 0 || pos != 0 || body != 28 || data != TAGS {
                break;
            }
        } else {
            let pcm = match &mut mode {
                Scan::Strict(sink) => sink.as_deref_mut(),
                Scan::Headers | Scan::Recover => None,
            };
            let Some(count) = decode_packets(&mut decoder, &page[27..body], data, pcm) else {
                break;
            };
            let full = granule + count * TICKS;
            if pos > MAX_FRAMES * TICKS + skip
                || !(flags == 0 && pos == full
                    || flags == 4 && pos > full - TICKS && pos <= full && pos % 3 == 0)
            {
                break;
            }
            granule = pos;
        }
        length += page.len() as u64;
        last = page;
        if flags == 4 {
            break;
        }
    }
    drop(reader);
    if headers_only {
        return Ok(length);
    }
    if let Scan::Strict(pcm) = mode {
        if granule <= skip || last.get(5) != Some(&4) || length != size {
            return Err(ArchiveError::Invalid("invalid or incomplete clip"));
        }
        if let Some(samples) = pcm {
            samples.truncate((granule / 3) as usize);
            samples.drain(..(skip / 3) as usize);
        }
        return Ok((granule - skip) / 3);
    }
    if granule <= skip {
        return Ok(0);
    }
    file.set_len(length)?;
    if last[5] != 4 {
        last[5] = 4;
        let checksum = crc(&last);
        last[22..26].copy_from_slice(&checksum.to_le_bytes());
        file.seek(SeekFrom::Start(length - last.len() as u64))?;
        file.write_all(&last)?;
    }
    file.sync_all()?;
    Ok((granule - skip) / 3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_crc_but_invalid_opus_fails_strict_read_and_recovers_prior_page() {
        let mut file = tempfile::tempfile().unwrap();
        let mut stream = Stream::new(&mut file, Encoder::new(20, false).unwrap()).unwrap();
        for _ in 0..PAGE_FRAMES {
            stream.push(&[0; FRAME], FRAME).unwrap();
        }
        let skip = u64::from(stream.skip);
        let pos = stream.samples * 3;
        // Code 3 claims one 20 ms frame but an impossible padding length.
        stream.append(&[0x0b, 0x41, 0xff]);
        stream.page(4, pos + TICKS).unwrap();
        drop(stream);
        assert!(validated_sample_count(&mut file).is_err());
        assert!(decode_clip(&mut file).is_err());
        assert_eq!(recover(&mut file).unwrap(), (pos - skip) / 3);
        assert_eq!(
            decode_clip(&mut file).unwrap().len() as u64,
            (pos - skip) / 3
        );
    }
}
