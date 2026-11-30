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

/// 按 [`Encode`] 的规则把字节读回来。
///
/// 有了它，编码规则才有对外承诺的意义：写下的字节要能被别的进程读回同一份结构。
/// 只写不读的编码只是内部细节，不能当作交换格式。
pub trait Decode: Sized {
    /// 按写入顺序取出各字段。
    ///
    /// # Errors
    ///
    /// 缓冲不足或判别式非法时返回 [`crate::error::ChainError::BadEncoding`]。
    fn decode_from(decoder: &mut Decoder<'_>) -> Result<Self, crate::error::ChainError>;
}

/// [`Encode`] 的反向操作。
///
/// 读取后必须调用 [`Decoder::finish`]：不检查剩余字节的话，攻击者可以在合法字节
/// 后面追加内容，得到「哈希不同但解析成同一结构」的两份串——同一份凭证会因此
/// 有两个身份。
pub struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    /// 在给定缓冲上从头开始读。
    #[must_use]
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// 读一个字节。
    ///
    /// # Errors
    ///
    /// 缓冲不足时返回错误。
    pub fn u8(&mut self) -> Result<u8, crate::error::ChainError> {
        Ok(self.take(1)?[0])
    }

    /// 读一个小端 `u32`。
    ///
    /// # Errors
    ///
    /// 缓冲不足时返回错误。
    pub fn u32(&mut self) -> Result<u32, crate::error::ChainError> {
        let mut bytes = [0_u8; 4];
        bytes.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(bytes))
    }

    /// 读一个小端 `u64`。
    ///
    /// # Errors
    ///
    /// 缓冲不足时返回错误。
    pub fn u64(&mut self) -> Result<u64, crate::error::ChainError> {
        let mut bytes = [0_u8; 8];
        bytes.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(bytes))
    }

    /// 读一段定长字节。
    ///
    /// # Errors
    ///
    /// 缓冲不足时返回错误。
    pub fn fixed<const N: usize>(&mut self) -> Result<[u8; N], crate::error::ChainError> {
        let mut out = [0_u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    /// 确认缓冲已被恰好读完。
    ///
    /// # Errors
    ///
    /// 仍有剩余字节时返回错误。
    pub fn finish(&self) -> Result<(), crate::error::ChainError> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(crate::error::ChainError::BadEncoding)
        }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], crate::error::ChainError> {
        let end = self
            .pos
            .checked_add(count)
            .ok_or(crate::error::ChainError::BadEncoding)?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or(crate::error::ChainError::BadEncoding)?;
        self.pos = end;
        Ok(slice)
    }
}

/// 十六进制小写表示。
///
/// 哈希与凭证要靠它落到命令行和日志里。用十六进制而不是 base64，是因为它不需要
/// 依赖、肉眼可辨大小写，而且复制粘贴时不会被自动换行吞掉字符。
#[must_use]
pub fn to_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

/// 解析十六进制串，大小写均可。
///
/// # Errors
///
/// 字符数为奇数或含非十六进制字符时返回 [`crate::error::ChainError::BadHex`]。
pub fn from_hex(text: &str) -> Result<Vec<u8>, crate::error::ChainError> {
    let raw = text.as_bytes();
    if !raw.len().is_multiple_of(2) {
        return Err(crate::error::ChainError::BadHex);
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for pair in raw.as_chunks::<2>().0 {
        let high = nibble(pair[0])?;
        let low = nibble(pair[1])?;
        out.push((high << 4) | low);
    }
    Ok(out)
}

fn nibble(byte: u8) -> Result<u8, crate::error::ChainError> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(crate::error::ChainError::BadHex),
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
