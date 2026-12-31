//! Minimal RFC 6455 WebSocket handshake and framing (zero extra dependencies).

use std::io::{self, Read, Write};

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

pub const OP_CONT: u8 = 0x0;
pub const OP_TEXT: u8 = 0x1;
pub const OP_BINARY: u8 = 0x2;
pub const OP_CLOSE: u8 = 0x8;
pub const OP_PING: u8 = 0x9;
pub const OP_PONG: u8 = 0xA;

#[derive(Debug, PartialEq, Eq)]
pub enum Message {
    Text(String),
    Binary(Vec<u8>),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close,
}

/// Computes `Sec-WebSocket-Accept` from the client's `Sec-WebSocket-Key` (RFC 6455 Section 1.3).
pub fn accept_key(client_key: &str) -> String {
    let mut input = Vec::with_capacity(client_key.len() + WS_GUID.len());
    input.extend_from_slice(client_key.trim().as_bytes());
    input.extend_from_slice(WS_GUID.as_bytes());
    base64_encode(&sha1(&input))
}

/// Reads one complete WebSocket message (reassembling fragmented data frames).
/// Returns `Ok(None)` on clean EOF before the next frame header.
pub fn read_message(r: &mut dyn Read, max_payload: usize) -> io::Result<Option<Message>> {
    let mut frag_op: Option<u8> = None;
    let mut frag_buf: Vec<u8> = Vec::new();

    loop {
        let Some((fin, opcode, payload)) = read_frame(r, max_payload)? else {
            return Ok(None);
        };
        match opcode {
            OP_PING => return Ok(Some(Message::Ping(payload))),
            OP_PONG => return Ok(Some(Message::Pong(payload))),
            OP_CLOSE => return Ok(Some(Message::Close)),
            OP_TEXT | OP_BINARY => {
                if frag_op.is_some() {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "unexpected data frame inside fragmented message"));
                }
                if fin {
                    return finish_data(opcode, payload);
                }
                frag_op = Some(opcode);
                frag_buf = payload;
            }
            OP_CONT => {
                let Some(op) = frag_op else {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "unexpected continuation frame"));
                };
                if frag_buf.len().saturating_add(payload.len()) > max_payload {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "websocket message too large"));
                }
                frag_buf.extend_from_slice(&payload);
                if fin {
                    let data = std::mem::take(&mut frag_buf);
                    return finish_data(op, data);
                }
            }
            _ => {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unsupported websocket opcode {opcode}")));
            }
        }
    }
}

fn finish_data(opcode: u8, payload: Vec<u8>) -> io::Result<Option<Message>> {
    if opcode == OP_TEXT {
        let text = String::from_utf8(payload).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8 in text frame"))?;
        Ok(Some(Message::Text(text)))
    } else {
        Ok(Some(Message::Binary(payload)))
    }
}

fn read_frame(r: &mut dyn Read, max_payload: usize) -> io::Result<Option<(bool, u8, Vec<u8>)>> {
    let mut head = [0u8; 2];
    match read_exact_or_eof(r, &mut head)? {
        false => return Ok(None),
        true => {}
    }
    let fin = (head[0] & 0x80) != 0;
    let opcode = head[0] & 0x0F;
    let masked = (head[1] & 0x80) != 0;
    let len7 = head[1] & 0x7F;

    let payload_len: usize = match len7 {
        0..=125 => len7 as usize,
        126 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            u16::from_be_bytes(b) as usize
        }
        127 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            let n = u64::from_be_bytes(b);
            usize::try_from(n).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "frame length overflow"))?
        }
        _ => unreachable!(),
    };
    if payload_len > max_payload {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "websocket frame too large"));
    }

    let mask = if masked {
        let mut m = [0u8; 4];
        r.read_exact(&mut m)?;
        Some(m)
    } else {
        None
    };

    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        r.read_exact(&mut payload)?;
    }
    if let Some(m) = mask {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= m[i & 3];
        }
    }
    Ok(Some((fin, opcode, payload)))
}

fn read_exact_or_eof(r: &mut dyn Read, buf: &mut [u8]) -> io::Result<bool> {
    let mut off = 0;
    while off < buf.len() {
        match r.read(&mut buf[off..]) {
            Ok(0) => {
                if off == 0 {
                    return Ok(false);
                }
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated websocket header"));
            }
            Ok(n) => off += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

pub fn write_text(w: &mut dyn Write, text: &str) -> io::Result<()> {
    write_server_frame(w, OP_TEXT, text.as_bytes())
}

pub fn write_pong(w: &mut dyn Write, payload: &[u8]) -> io::Result<()> {
    let capped = &payload[..payload.len().min(125)];
    write_server_frame(w, OP_PONG, capped)
}

pub fn write_close(w: &mut dyn Write, code: u16) -> io::Result<()> {
    write_server_frame(w, OP_CLOSE, &code.to_be_bytes())
}

fn write_server_frame(w: &mut dyn Write, opcode: u8, payload: &[u8]) -> io::Result<()> {
    let mut header = Vec::with_capacity(10);
    header.push(0x80 | (opcode & 0x0F));
    let len = payload.len();
    if len <= 125 {
        header.push(len as u8);
    } else if len <= u16::MAX as usize {
        header.push(126);
        header.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        header.push(127);
        header.extend_from_slice(&(len as u64).to_be_bytes());
    }
    w.write_all(&header)?;
    w.write_all(payload)?;
    w.flush()
}

/// Writes a masked client-to-server WebSocket frame (RFC 6455). Useful for clients and tests.
pub fn write_client_frame(w: &mut dyn Write, opcode: u8, payload: &[u8], mask: [u8; 4]) -> io::Result<()> {
    let mut header = Vec::with_capacity(14);
    header.push(0x80 | (opcode & 0x0F));
    let len = payload.len();
    if len <= 125 {
        header.push(0x80 | len as u8);
    } else if len <= u16::MAX as usize {
        header.push(0x80 | 126);
        header.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        header.push(0x80 | 127);
        header.extend_from_slice(&(len as u64).to_be_bytes());
    }
    header.extend_from_slice(&mask);
    w.write_all(&header)?;
    let mut masked = Vec::with_capacity(len);
    for (i, &b) in payload.iter().enumerate() {
        masked.push(b ^ mask[i & 3]);
    }
    w.write_all(&masked)?;
    w.flush()
}

/// FIPS 180-4 SHA-1 (used strictly for RFC 6455 Sec-WebSocket-Accept handshake).
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    for chunk in msg.chunks_exact(64) {
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    for (i, h) in [h0, h1, h2, h3, h4].into_iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&h.to_be_bytes());
    }
    out
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 0x3F) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 0x3F) as usize] as char } else { '=' });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn rfc6455_accept_key_vector() {
        assert_eq!(accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    }

    #[test]
    fn masked_binary_and_text_roundtrip() {
        let mut wire = Vec::new();
        let big = vec![0x5Au8; 10_240];
        write_client_frame(&mut wire, OP_BINARY, &big, [0x12, 0x34, 0x56, 0x78]).unwrap();
        write_client_frame(&mut wire, OP_TEXT, br#"{"type":"finish"}"#, [0xAA, 0xBB, 0xCC, 0xDD]).unwrap();
        write_client_frame(&mut wire, OP_CLOSE, &1000u16.to_be_bytes(), [1, 2, 3, 4]).unwrap();

        let mut cur = Cursor::new(wire);
        assert_eq!(read_message(&mut cur, 1024 * 1024).unwrap(), Some(Message::Binary(big)));
        assert_eq!(read_message(&mut cur, 1024 * 1024).unwrap(), Some(Message::Text("{\"type\":\"finish\"}".into())));
        assert_eq!(read_message(&mut cur, 1024 * 1024).unwrap(), Some(Message::Close));
        assert_eq!(read_message(&mut cur, 1024 * 1024).unwrap(), None);
    }

    #[test]
    fn fragmented_message_reassembly() {
        // Two unmasked fragments: BIN(fin=0, [1,2]) + CONT(fin=1, [3,4,5])
        let wire = vec![OP_BINARY, 2, 1, 2, 0x80 | OP_CONT, 3, 3, 4, 5];
        let mut cur = Cursor::new(wire);
        assert_eq!(read_message(&mut cur, 1024).unwrap(), Some(Message::Binary(vec![1, 2, 3, 4, 5])));
    }

    #[test]
    fn oversized_frame_rejected() {
        let mut wire = Vec::new();
        write_client_frame(&mut wire, OP_BINARY, &[0u8; 200], [1, 2, 3, 4]).unwrap();
        let mut cur = Cursor::new(wire);
        assert!(read_message(&mut cur, 100).is_err());
    }
}
