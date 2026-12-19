<!-- Made by docs/readme/build.py from docs/readme/texts.txt: change it there. -->
<div align="center">

<img src="../../docs/media/banner.svg" alt="PhoneToPC" width="100%">

<h3>手机负责拍摄，电脑负责分析，约十分之一秒后结果就回到手机屏幕上。</h3>

<a href="../../README.md"><img alt="English" height="28" src="https://img.shields.io/badge/English-30363d?style=for-the-badge"></a> <a href="README.tr.md"><img alt="Türkçe" height="28" src="https://img.shields.io/badge/T%C3%BCrk%C3%A7e-30363d?style=for-the-badge"></a> <a href="README.de.md"><img alt="Deutsch" height="28" src="https://img.shields.io/badge/Deutsch-30363d?style=for-the-badge"></a> <a href="README.fr.md"><img alt="Français" height="28" src="https://img.shields.io/badge/Fran%C3%A7ais-30363d?style=for-the-badge"></a> <a href="README.es.md"><img alt="Español" height="28" src="https://img.shields.io/badge/Espa%C3%B1ol-30363d?style=for-the-badge"></a> <a href="README.pt.md"><img alt="Português" height="28" src="https://img.shields.io/badge/Portugu%C3%AAs-30363d?style=for-the-badge"></a> <a href="README.it.md"><img alt="Italiano" height="28" src="https://img.shields.io/badge/Italiano-30363d?style=for-the-badge"></a> <a href="README.ru.md"><img alt="Русский" height="28" src="https://img.shields.io/badge/%D0%A0%D1%83%D1%81%D1%81%D0%BA%D0%B8%D0%B9-30363d?style=for-the-badge"></a> <a href="README.zh.md"><img alt="简体中文" height="28" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-10b981?style=for-the-badge"></a> <a href="README.ja.md"><img alt="日本語" height="28" src="https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-30363d?style=for-the-badge"></a> <a href="README.ko.md"><img alt="한국어" height="28" src="https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-30363d?style=for-the-badge"></a> <a href="README.ar.md"><img alt="العربية" src="../../docs/media/ar.svg"></a>

[![Release](https://img.shields.io/github/v/release/jeaxwdd/PhoneToPC?style=flat-square&color=10b981)](https://github.com/jeaxwdd/PhoneToPC/releases/latest) [![Downloads](https://img.shields.io/github/downloads/jeaxwdd/PhoneToPC/total?style=flat-square&color=3b82f6)](https://github.com/jeaxwdd/PhoneToPC/releases) [![AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-f59e0b?style=flat-square)](../../LICENSE) ![Windows + Android](https://img.shields.io/badge/Windows-Android-6366f1?style=flat-square) [![jeaxtech.org](https://img.shields.io/badge/download-jeaxtech.org-8dff6a?style=flat-square)](https://jeaxtech.org/apps/phonetopc)

</div>

PhoneToPC 把安卓手机的摄像头画面发送到你的 Windows 电脑。电脑会找出车辆、行人和动物，识别车牌和交通标志，并实时画在手机屏幕上。免费且开源。

> [!IMPORTANT]
> **两个应用都需要安装。** 请在 Windows 电脑和安卓手机上都安装 PhoneToPC，然后用电脑显示的代码连接两者。只装其中一个无法使用。

<p align="center">
  <a href="https://github.com/jeaxwdd/PhoneToPC/releases/latest/download/PhoneToPC-Setup.exe"><img alt="下载 Windows 版" height="46" src="https://img.shields.io/badge/%E4%B8%8B%E8%BD%BD%20Windows%20%E7%89%88-0078d4?style=for-the-badge"></a>
  <a href="https://github.com/jeaxwdd/PhoneToPC/releases/latest/download/PhoneToPC.apk"><img alt="下载 Android 版" height="46" src="https://img.shields.io/badge/%E4%B8%8B%E8%BD%BD%20Android%20%E7%89%88-0f9d58?style=for-the-badge&logo=android&logoColor=white"></a>
</p>

<p align="center"><img src="../../docs/media/demo.webp" alt="PhoneToPC" width="100%"></p>

## 实际效果

<table>
<tr>
<td width="33%" valign="top"><img src="../../docs/media/warning.webp" alt="提前提醒"><br><b>提前提醒</b><br>当有人或物体在你前方很近时，方框会变红。</td>
<td width="33%" valign="top"><img src="../../docs/media/plate.webp" alt="识别车牌"><br><b>识别车牌</b><br>支持土耳其和 41 个欧洲国家。每个车牌都保存在你的电脑上。</td>
<td width="33%" valign="top"><img src="../../docs/media/signs.webp" alt="识别交通标志"><br><b>识别交通标志</b><br>支持土耳其、欧洲和美国的标志，并显示当前限速。</td>
</tr>
<tr>
<td width="33%" valign="top"><img src="../../docs/media/people.webp" alt="跟踪人群"><br><b>跟踪人群</b><br>每个人都有自己的方框，并始终跟着他。</td>
<td width="33%" valign="top"><img src="../../docs/media/animals.webp" alt="发现动物"><br><b>发现动物</b><br>共十种，从猫狗到马、牛和熊。</td>
<td width="33%" valign="top"><img src="../../docs/media/numbers.webp" alt="显示工作状态"><br><b>显示工作状态</b><br>电脑窗口实时显示数量、速度和延迟。</td>
</tr>
</table>

## 功能

- **车辆、行人和动物**: 汽车、公交车、卡车、摩托车、自行车、行人和动物。即使手机晃动，方框也不会偏离。
- **距离和速度**: 为每辆车给出估算值，并说明它在行驶还是停止。
- **警告**: 前车太近或刹车时，以及前方有人或动物时发出提醒。
- **人物分析**: 身体线条、面部轮廓和双手，以及手里拿着什么、穿戴着什么。不会识别此人是谁。
- **红绿灯和飞行器**: 红灯、黄灯或绿灯；飞机或直升机。
- **夜间模式**: 在暗处获得更多光线，画面更亮。
- **视频**: 以 1080p 录制到相册，方框一并录入。
- **在外也能用**: 使用移动数据也可以。只需输入一次代码，之后自动连接。
- **省流量**: 静止画面每小时约 0.3 GB，街道画面 0.6 到 0.8 GB。
- **关闭电脑**: 在手机上操作，使用你在电脑上设置的密码。

## 工作原理

手机把压缩视频直接发送到你的电脑。电脑的显卡运行 AI 模型，只把位置和名称传回来，然后手机把方框画在实时画面上。

<p align="center"><img src="../../docs/media/flow.svg" alt="Android → Windows → Android" width="100%"></p>

<p align="center"><img src="../../docs/media/desk.webp" alt="PhoneToPC" width="80%"></p>

## 安装

### 在电脑上

1. 下载并打开 `PhoneToPC-Setup.exe`，然后点击安装。不需要管理员权限。
2. 如果 Windows 显示警告，请选择“更多信息”，再选择“仍要运行”。该文件没有付费证书。
3. 打开 PhoneToPC，它会显示一个 8 位代码。

### 在手机上

1. 下载并打开 `PhoneToPC.apk`。如果 Android 询问，请允许安装。
2. 允许使用摄像头。位置权限是可选的，可让速度更准确。
3. 输入电脑上的代码并连接。只需操作一次。

## 系统要求

| | |
|---|---|
| **电脑** | Windows 10 或 11，64 位 |
| **显卡** | 支持 DirectX 12 的显卡画面更流畅；没有则较慢 |
| **手机** | Android 8 或更高版本 |
| **网络** | 同一 Wi-Fi，或两台设备都能上网 |

## 隐私与安全

- 视频从手机直接传到电脑，并使用 AES-256 加密。没有账号，也没有视频服务器。
- 为了找到对方，两台设备会通过 ntfy.sh 交换一条简短的加密消息，并向公共 STUN 服务器查询自己的地址。
- 车牌保存在你的电脑上。车牌属于个人数据，请遵守当地法律。你可以设置每 48 小时自动删除。
- PhoneToPC 只是辅助工具，不是安全系统。距离和速度都是估算值，也可能漏掉目标。开车时请勿使用手机。

## 常见问题

<details><summary><b>代码会变吗？</b></summary>

不会。在你从电脑上更改之前，它一直不变。

</details>

<details><summary><b>提示网络阻止了连接。</b></summary>

有些移动网络不允许直接连接。请换一个网络，或使用同一 Wi-Fi。

</details>

<details><summary><b>有 iPhone 版吗？</b></summary>

暂时没有。

</details>

## 从源代码运行

需要 Python 3.12。从最新版本下载 `models.zip` 并解压到 `server/`。技术指南（英文）介绍了 Android 应用、测试和所有选项。

```powershell
git clone https://github.com/jeaxwdd/PhoneToPC.git
cd PhoneToPC\server
py -3.12 -m pip install -r requirements.txt
py -3.12 server.py --provider dml
```

[docs/GUIDE.md](../../docs/GUIDE.md) · [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md)

## 许可证与致谢

PhoneToPC 是采用 GNU AGPL-3.0 许可证的自由软件。你可以使用、修改和分享；如果发布修改后的版本，也必须公开其源代码。他人提供的模型、库和图片： [THIRD_PARTY.md](../../THIRD_PARTY.md)
