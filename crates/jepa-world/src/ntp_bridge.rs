//! Zero-dependency NTP capsule serializer for SJ-9.

use jepa_core::rng::Pcg32;

const MAGIC: &[u8; 6] = b"NTPJ1\0";

#[derive(Clone, Debug, PartialEq)]
pub struct NtpCapsule {
    pub task: String,
    pub z: Vec<f32>,
    pub energy: f32,
    pub spectral_rho: Vec<f32>,
    pub effective_rank: f32,
    pub sha256: [u8; 32],
}

fn put_u32(out: &mut Vec<u8>, v: u32) { out.extend_from_slice(&v.to_le_bytes()); }
fn put_f32(out: &mut Vec<u8>, v: f32) { out.extend_from_slice(&v.to_bits().to_le_bytes()); }
fn get_u32(b: &[u8], p: &mut usize) -> Option<u32> {
    if *p + 4 > b.len() { return None; }
    let v = u32::from_le_bytes([b[*p], b[*p+1], b[*p+2], b[*p+3]]);
    *p += 4; Some(v)
}
fn get_f32(b: &[u8], p: &mut usize) -> Option<f32> {
    get_u32(b, p).map(f32::from_bits)
}

impl NtpCapsule {
    pub fn new(task: &str, z: Vec<f32>, energy: f32, spectral_rho: Vec<f32>, effective_rank: f32) -> Self {
        let mut c = NtpCapsule { task: task.to_string(), z, energy, spectral_rho, effective_rank, sha256: [0; 32] };
        c.sha256 = sha256(&c.payload());
        c
    }
    fn payload(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        put_u32(&mut out, self.task.len() as u32);
        out.extend_from_slice(self.task.as_bytes());
        put_u32(&mut out, self.z.len() as u32);
        for v in &self.z { put_f32(&mut out, *v); }
        put_f32(&mut out, self.energy);
        put_u32(&mut out, self.spectral_rho.len() as u32);
        for v in &self.spectral_rho { put_f32(&mut out, *v); }
        put_f32(&mut out, self.effective_rank);
        out
    }
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.payload();
        out.extend_from_slice(&self.sha256);
        out
    }
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 6 + 4 + 32 || &bytes[..6] != MAGIC { return None; }
        let mut p = 6usize;
        let tlen = get_u32(bytes, &mut p)? as usize;
        if p + tlen > bytes.len() { return None; }
        let task = String::from_utf8(bytes[p..p+tlen].to_vec()).ok()?;
        p += tlen;
        let zlen = get_u32(bytes, &mut p)? as usize;
        if zlen > 1_000_000 { return None; }
        let mut z = Vec::with_capacity(zlen);
        for _ in 0..zlen { z.push(get_f32(bytes, &mut p)?); }
        let energy = get_f32(bytes, &mut p)?;
        let rlen = get_u32(bytes, &mut p)? as usize;
        if rlen > 1_000_000 { return None; }
        let mut rho = Vec::with_capacity(rlen);
        for _ in 0..rlen { rho.push(get_f32(bytes, &mut p)?); }
        let effective_rank = get_f32(bytes, &mut p)?;
        if p + 32 != bytes.len() { return None; }
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&bytes[p..p+32]);
        let capsule = NtpCapsule { task, z, energy, spectral_rho: rho, effective_rank, sha256: digest };
        if sha256(&capsule.payload()) != digest { return None; }
        Some(capsule)
    }
    pub fn hex_digest(&self) -> String { self.sha256.iter().map(|b| format!("{:02x}", b)).collect() }
    pub fn payload_for_test(&self) -> Vec<u8> { self.payload() }
}

pub fn demo_capsule(task: &str) -> NtpCapsule {
    let mut rng = Pcg32::new(task.bytes().fold(0x9e3779b97f4a7c15u64, |h, b| h.rotate_left(5) ^ b as u64));
    let z: Vec<f32> = (0..16).map(|_| rng.next_gauss() * 0.1).collect();
    let rho: Vec<f32> = (0..4).map(|i| 0.99 - 0.07 * i as f32 + 0.01 * rng.next_f32()).collect();
    let energy = 0.25 + 0.5 * rng.next_f32();
    let effective_rank = 4.0 + 2.0 * rng.next_f32();
    NtpCapsule::new(task, z, energy, rho, effective_rank)
}

/// Pure-Rust SHA-256 (FIPS 180-4).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
    ];
    let mut h = [0x6a09e667u32,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 { msg.push(0); }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4*i], chunk[4*i+1], chunk[4*i+2], chunk[4*i+3]]);
        }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) = (h[0],h[1],h[2],h[3],h[4],h[5],h[6],h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(temp1);
            d = c; c = b; b = a; a = temp1.wrapping_add(temp2);
        }
        h[0]=h[0].wrapping_add(a); h[1]=h[1].wrapping_add(b); h[2]=h[2].wrapping_add(c); h[3]=h[3].wrapping_add(d);
        h[4]=h[4].wrapping_add(e); h[5]=h[5].wrapping_add(f); h[6]=h[6].wrapping_add(g); h[7]=h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for i in 0..8 { out[4*i..4*i+4].copy_from_slice(&h[i].to_be_bytes()); }
    out
}
