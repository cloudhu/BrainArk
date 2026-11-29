//! 定长帧的二进制编解码。
//!
//! 不引序列化框架，理由是这里的报文结构固定且窄：一条脉冲六个字段，一个 tick
//! 一次。手写编码能把每条消息压到 30 字节上下，也避免了为一层通用格式付出
//! 字符串键与浮点解析的开销——1 ms 一个 tick，这点开销会被放大一千倍。
//!
//! 帧格式为 `长度(u32 小端) + 载荷`，长度上限 [`MAX_FRAME`]。所有多字节整数
//! 与浮点都按位展开成小端字节，因此收发两端不依赖本机的对齐或 ABI。
//!
//! 读取方法的失败只有一种情形——「报文到这里就结束了」，或字段取值非法。
//! 逐条写 `# Errors` 只是把同一句话抄十遍，故在模块级统一关掉这条 lint。
#![allow(clippy::missing_errors_doc)]

/// 单帧载荷上限（字节）。
///
/// 设上限不是为了限制规模，而是为了让「收到一段乱码」变成一个明确的错误，
/// 而不是一次按乱码里声明的长度去分配内存的崩溃。
pub const MAX_FRAME: usize = 64 * 1024 * 1024;

/// 编码器。
#[derive(Debug, Default)]
pub struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    /// 新建编码器。
    #[must_use]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// 预分配容量。
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    /// 写入一个字节。
    pub fn u8(&mut self, value: u8) {
        self.buf.push(value);
    }

    /// 写入布尔值，按 0/1 编码。
    pub fn bool(&mut self, value: bool) {
        self.buf.push(u8::from(value));
    }

    /// 写入 `u32`。
    pub fn u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// 写入 `u64`。
    pub fn u64(&mut self, value: u64) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// 写入 `f32`，按位展开。
    ///
    /// 不用十进制文本：`9.0` 与 `9.000001` 在文本格式里长度不同、解析还可能
    /// 差一个 ulp，而仿真要求跨进程逐位相同。
    pub fn f32(&mut self, value: f32) {
        self.buf.extend_from_slice(&value.to_bits().to_le_bytes());
    }

    /// 写入长度前缀的字节串。
    pub fn bytes(&mut self, value: &[u8]) {
        self.u32(value.len() as u32);
        self.buf.extend_from_slice(value);
    }

    /// 写入长度前缀的 UTF-8 字符串。
    pub fn str(&mut self, value: &str) {
        self.bytes(value.as_bytes());
    }

    /// 取出底层缓冲。
    #[must_use]
    pub fn into_inner(self) -> Vec<u8> {
        self.buf
    }

    /// 已写入的字节数。
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// 是否没有写入任何内容。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

/// 解码器。
#[derive(Debug)]
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    /// 从字节切片创建解码器。
    #[must_use]
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(len).ok_or("长度溢出")?;
        if end > self.buf.len() {
            return Err("报文提前结束");
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    /// 读取一个字节。
    pub fn u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.take(1)?[0])
    }

    /// 读取布尔值，只接受 0/1。
    pub fn bool(&mut self) -> Result<bool, &'static str> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("布尔字段取值非法"),
        }
    }

    /// 读取 `u32`。
    pub fn u32(&mut self) -> Result<u32, &'static str> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// 读取 `u64`。
    pub fn u64(&mut self) -> Result<u64, &'static str> {
        let bytes = self.take(8)?;
        let mut array = [0_u8; 8];
        array.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(array))
    }

    /// 读取 `f32`。
    pub fn f32(&mut self) -> Result<f32, &'static str> {
        Ok(f32::from_bits(self.u32()?))
    }

    /// 读取长度前缀的字节串。
    pub fn bytes(&mut self) -> Result<&'a [u8], &'static str> {
        let len = self.u32()? as usize;
        self.take(len)
    }

    /// 读取长度前缀的字符串。
    pub fn str(&mut self) -> Result<&'a str, &'static str> {
        std::str::from_utf8(self.bytes()?).map_err(|_| "字符串不是合法 UTF-8")
    }

    /// 读取一个长度前缀的集合，逐项解析。
    pub fn list<T>(
        &mut self,
        mut item: impl FnMut(&mut Self) -> Result<T, &'static str>,
    ) -> Result<Vec<T>, &'static str> {
        let count = self.u32()? as usize;
        // 先按字节数粗筛：每项至少 1 字节，否则 count 可能是乱码。
        if count > self.buf.len() - self.pos.min(self.buf.len()) + 1 {
            return Err("集合长度超出报文");
        }
        let mut items = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            items.push(item(self)?);
        }
        Ok(items)
    }

    /// 读取完毕且没有剩余字节才算正常。
    pub fn finish(&self) -> Result<(), &'static str> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err("报文尾部有多余字节")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_primitives() {
        let mut writer = Writer::new();
        writer.u8(7);
        writer.bool(true);
        writer.u32(0xdead_beef);
        writer.u64(0x0123_4567_89ab_cdef);
        writer.f32(-71.25);
        writer.str("韦尼克");
        let bytes = writer.into_inner();

        let mut reader = Reader::new(&bytes);
        assert_eq!(reader.u8().unwrap(), 7);
        assert!(reader.bool().unwrap());
        assert_eq!(reader.u32().unwrap(), 0xdead_beef);
        assert_eq!(reader.u64().unwrap(), 0x0123_4567_89ab_cdef);
        assert_eq!(reader.f32().unwrap().to_bits(), (-71.25_f32).to_bits());
        assert_eq!(reader.str().unwrap(), "韦尼克");
        assert!(reader.finish().is_ok());
    }

    #[test]
    fn truncated_payload_is_rejected() {
        let mut writer = Writer::new();
        writer.u64(1);
        let bytes = writer.into_inner();
        let mut reader = Reader::new(&bytes[..4]);
        assert!(reader.u64().is_err(), "截断的报文必须报错而不是猜测");
    }

    #[test]
    fn trailing_garbage_is_rejected() {
        let mut writer = Writer::new();
        writer.u8(1);
        writer.u8(2);
        let bytes = writer.into_inner();
        // 只读一个字段，缓冲区还剩一个字节：说明两端协议不一致。
        let mut reader = Reader::new(&bytes);
        assert_eq!(reader.u8().unwrap(), 1);
        assert!(reader.finish().is_err());
    }

    #[test]
    fn absurd_collection_length_is_rejected() {
        let mut writer = Writer::new();
        writer.u32(u32::MAX);
        let bytes = writer.into_inner();
        let mut reader = Reader::new(&bytes);
        let result = reader.list(Reader::u8);
        assert!(result.is_err(), "声称有几亿项的报文不该被分配内存");
    }
}
