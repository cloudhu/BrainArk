//! 规范编码：凡是参与签名的结构，都用这里的函数序列化。
//!
//! 不用 serde 是刻意的。JSON 的字段顺序、空白、数字写法都可以变，同一份语义能签出
//! 不同的字节；换一个语言重写验证端时，这种差异会变成"签名对不上"的幽灵故障，
//! 而且极难定位。定宽小端 + 长度前缀没有这种自由度：只要按同样规则写，字节就唯一。
//!
//! 规则本身很短，所以每条都写死在这里：
//!
//! - 整数：小端定宽，`u32` 四字节、`u64` 八字节，不做变长压缩
//! - 字节串：`u32` 长度前缀 + 内容
//! - 定长字节（公钥、哈希、签名）：直接追加，不加前缀，长度由类型决定
//! - 枚举：`u8` 判别式 + 载荷，判别式取声明顺序，不得重排

/// 追加单字节。
pub fn put_u8(out: &mut Vec<u8>, value: u8) {
    out.push(value);
}

/// 追加 `u32`（小端）。
pub fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// 追加 `u64`（小端）。
pub fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// 追加变长字节串：长度前缀 + 内容。
pub fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    // 长度按 u32 编码而不是 usize：`usize` 宽度随平台变，32 位与 64 位机器会签出
    // 不同的字节，这是跨平台验签最容易踩的坑。
    put_u32(out, bytes.len() as u32);
    out.extend_from_slice(bytes);
}

/// 追加定长字节：不加前缀。
///
/// 公钥、地址、哈希都是定长的，加前缀只会让签名消息变长而不增加任何信息。
pub fn put_fixed(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(bytes);
}

/// 把一个可编码的结构追加到输出。
///
/// 用 trait 而不是给每个类型写自由函数，是为了让"哪些结构参与签名"在类型上可见：
/// 实现了 [`Encode`] 的类型，字节表示就是它对外承诺的规范形式。
pub trait Encode {
    /// 把自身追加到 `out`。
    fn encode_into(&self, out: &mut Vec<u8>);

    /// 返回规范字节。
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integers_are_fixed_width_little_endian() {
        let mut out = Vec::new();
        put_u32(&mut out, 1);
        assert_eq!(out, [1, 0, 0, 0]);

        let mut out = Vec::new();
        put_u64(&mut out, 1);
        assert_eq!(out, [1, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn byte_strings_carry_a_length_prefix() {
        let mut out = Vec::new();
        put_bytes(&mut out, b"ab");
        assert_eq!(out, [2, 0, 0, 0, b'a', b'b']);
    }

    #[test]
    fn encoding_is_stable_across_calls() {
        let mut first = Vec::new();
        put_u64(&mut first, 42);
        put_bytes(&mut first, b"x");
        let second = {
            let mut out = Vec::new();
            put_u64(&mut out, 42);
            put_bytes(&mut out, b"x");
            out
        };
        assert_eq!(first, second);
    }
}
