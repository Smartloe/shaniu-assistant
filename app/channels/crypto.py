"""渠道加密工具：飞书与企业微信共用的 AES-256-CBC 加解密与签名。

- 飞书：key = SHA256(encrypt_key)；IV 为密文前 16 字节；PKCS7 填充。
- 企业微信：key = Base64Decode(encoding_aes_key + "=")（32 字节）；IV = key[:16]；
  明文结构为 16 字节随机串 + 4 字节消息长度（网络序）+ 消息体 + corp_id；PKCS7（块长 32）填充。
"""

from __future__ import annotations

import base64
import hashlib
import os
import struct

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes


def _pkcs7_pad(data: bytes, block_size: int) -> bytes:
    pad = block_size - (len(data) % block_size)
    return data + bytes([pad]) * pad


def _pkcs7_unpad(data: bytes) -> bytes:
    if not data:
        raise ValueError("空数据无法去填充")
    pad = data[-1]
    if pad < 1 or pad > 32 or data[-pad:] != bytes([pad]) * pad:
        raise ValueError("PKCS7 填充不合法")
    return data[:-pad]


def aes_cbc_encrypt(key: bytes, iv: bytes, plaintext: bytes, block_size: int = 16) -> bytes:
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
    encryptor = cipher.encryptor()
    return encryptor.update(_pkcs7_pad(plaintext, block_size)) + encryptor.finalize()


def aes_cbc_decrypt(key: bytes, iv: bytes, ciphertext: bytes) -> bytes:
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv))
    decryptor = cipher.decryptor()
    return _pkcs7_unpad(decryptor.update(ciphertext) + decryptor.finalize())


# ---------------------------------------------------------------- 飞书


def feishu_decrypt(encrypt_b64: str, encrypt_key: str) -> str:
    """解密飞书加密事件，返回明文 JSON 字符串。"""
    key = hashlib.sha256(encrypt_key.encode("utf-8")).digest()
    raw = base64.b64decode(encrypt_b64)
    iv, ciphertext = raw[:16], raw[16:]
    return aes_cbc_decrypt(key, iv, ciphertext).decode("utf-8")


def feishu_encrypt(plaintext: str, encrypt_key: str, iv: bytes | None = None) -> str:
    key = hashlib.sha256(encrypt_key.encode("utf-8")).digest()
    iv = iv or os.urandom(16)
    ciphertext = aes_cbc_encrypt(key, iv, plaintext.encode("utf-8"))
    return base64.b64encode(iv + ciphertext).decode("ascii")


# ---------------------------------------------------------------- 企业微信


def wecom_key(encoding_aes_key: str) -> bytes:
    return base64.b64decode(encoding_aes_key + "=")


def wecom_decrypt(encrypt_b64: str, encoding_aes_key: str, corp_id: str) -> str:
    """解密企业微信回调消息，返回内层 XML，并校验 corp_id。"""
    key = wecom_key(encoding_aes_key)
    plain = aes_cbc_decrypt(key, key[:16], base64.b64decode(encrypt_b64))
    msg_len = struct.unpack(">I", plain[16:20])[0]
    message = plain[20 : 20 + msg_len]
    tail_corp = plain[20 + msg_len :].decode("utf-8")
    if corp_id and tail_corp != corp_id:
        raise ValueError("企业微信消息 corp_id 不匹配")
    return message.decode("utf-8")


def wecom_encrypt(message_xml: str, encoding_aes_key: str, corp_id: str) -> str:
    key = wecom_key(encoding_aes_key)
    msg = message_xml.encode("utf-8")
    plain = os.urandom(16) + struct.pack(">I", len(msg)) + msg + corp_id.encode("utf-8")
    return base64.b64encode(aes_cbc_encrypt(key, key[:16], plain, block_size=32)).decode("ascii")


def wecom_signature(token: str, timestamp: str, nonce: str, encrypt: str) -> str:
    """企业微信 msg_signature：token/timestamp/nonce/encrypt 排序拼接后 SHA1。"""
    joined = "".join(sorted([token, timestamp, nonce, encrypt]))
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()
