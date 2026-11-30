//! 本机密钥文件。
//!
//! 32 字节种子原样存盘，不加口令、不做自制加密。这是刻意的取舍：加密需要一个
//! 口令，而命令行里的口令会进 shell 历史、进进程列表、进 CI 日志——这三种泄露
//! 每一种都比「一个权限受限的普通文件」更现实。自制加密（异或一个口令、套一层
//! 自写 AES）比不加密更糟：它给人安全感，却挡不住任何真正的攻击。
//!
//! 该做的是把边界说清楚：这个文件就是私钥。丢了就失去账户，泄露就等于丢钱。
//! 真到了「账户里有钱」的阶段，应当换系统密钥环或硬件钱包，而不是在这里加层壳。

use std::fs;
use std::io::Write as _;
use std::path::Path;

use brain_ark_chain::{Account, SECRET_KEY_LEN};

/// 读取本机密钥文件；不存在则新建一个。
///
/// 新建时用系统熵生成种子，写盘并 `sync_all`。不同步的话，断电后可能只留下一个
/// 空文件——而空文件会被下一次启动判为「长度不对」，账户连同地址一起消失。
///
/// # Errors
///
/// 文件长度不符、系统熵不可用、读写失败时返回错误描述。
pub fn load_or_create(path: &Path) -> Result<Account, String> {
    match fs::read(path) {
        Ok(bytes) => {
            let seed: [u8; SECRET_KEY_LEN] = bytes.as_slice().try_into().map_err(|_| {
                format!(
                    "{} 长度为 {} 字节，不是 {SECRET_KEY_LEN} 字节的密钥文件；\
                     拒绝按猜测的格式解释它",
                    path.display(),
                    bytes.len()
                )
            })?;
            Ok(Account::from_seed(&seed))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => create(path),
        Err(error) => Err(format!("读取 {} 失败：{error}", path.display())),
    }
}

fn create(path: &Path) -> Result<Account, String> {
    let mut seed = [0_u8; SECRET_KEY_LEN];
    getrandom::fill(&mut seed).map_err(|_| "系统熵不可用，拒绝生成弱密钥".to_owned())?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|error| format!("创建目录 {} 失败：{error}", parent.display()))?;
    }

    let mut file =
        fs::File::create(path).map_err(|error| format!("创建 {} 失败：{error}", path.display()))?;
    file.write_all(&seed)
        .map_err(|error| format!("写入 {} 失败：{error}", path.display()))?;
    file.sync_all()
        .map_err(|error| format!("落盘 {} 失败：{error}", path.display()))?;
    // Unix 上默认权限受 umask 影响，可能被同组或其他用户读到。
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))
            .map_err(|error| format!("设置 {} 权限失败：{error}", path.display()))?;
    }

    println!(
        "新建账户密钥文件 {}（这就是私钥，请自行备份；丢失即失去该账户）",
        path.display()
    );
    Ok(Account::from_seed(&seed))
}
