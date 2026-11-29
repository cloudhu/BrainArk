//! 传输与错误类型：长度前缀帧 + 报文。

use std::fmt;
use std::io::{self, Read, Write};
use std::net::TcpStream;

use crate::protocol::Message;
use crate::wire::MAX_FRAME;

/// 通信层错误。
#[derive(Debug)]
pub enum NetError {
    /// 套接字读写失败。
    Io(io::Error),
    /// 帧或报文结构非法。
    Codec(String),
    /// 对端违反了会话约定（版本、分片号、tick 序号）。
    Protocol(String),
}

impl fmt::Display for NetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "网络错误：{error}"),
            Self::Codec(reason) => write!(f, "报文解析失败：{reason}"),
            Self::Protocol(reason) => write!(f, "会话异常：{reason}"),
        }
    }
}

impl std::error::Error for NetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Codec(_) | Self::Protocol(_) => None,
        }
    }
}

impl From<io::Error> for NetError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// 发送一条报文。
///
/// 打开 `TCP_NODELAY`：一个 tick 就是一次往返，若让 Nagle 算法把两个 tick 的
/// 小包合并，等待时间会翻倍，而这里本来就没有多少包可以合并。
///
/// # Errors
///
/// 对端关闭或写入失败时返回错误。
pub fn write_message(stream: &mut TcpStream, message: &Message) -> Result<(), NetError> {
    let payload = message.encode();
    if payload.len() > MAX_FRAME {
        return Err(NetError::Protocol(format!(
            "报文 {} 字节超过上限 {MAX_FRAME}",
            payload.len()
        )));
    }
    let mut frame = Vec::with_capacity(payload.len() + 4);
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(&payload);
    stream.write_all(&frame)?;
    stream.flush().map_err(NetError::Io)
}

/// 读取一条报文。
///
/// # Errors
///
/// 对端关闭、帧长度越界或报文结构非法时返回错误。
pub fn read_message(stream: &mut TcpStream) -> Result<Message, NetError> {
    let mut header = [0_u8; 4];
    stream.read_exact(&mut header)?;
    let len = u32::from_le_bytes(header) as usize;
    if len > MAX_FRAME {
        // 不在读之前就按声明长度分配：乱码里的长度可以是 4 GB。
        return Err(NetError::Codec(format!(
            "帧长度 {len} 超过上限 {MAX_FRAME}"
        )));
    }
    let mut payload = vec![0_u8; len];
    stream.read_exact(&mut payload)?;
    Message::decode(&payload).map_err(NetError::Codec)
}

/// 把套接字设为低延迟模式。
///
/// # Errors
///
/// 系统调用失败时返回错误。
pub fn tune(stream: &TcpStream) -> Result<(), NetError> {
    stream.set_nodelay(true)?;
    Ok(())
}
