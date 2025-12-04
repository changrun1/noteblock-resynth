#!/usr/bin/env python3
"""
YouTube 影片下載腳本
使用 yt-dlp 下載 YouTube 影片
"""

import subprocess
import sys
import os

def check_and_install_ytdlp():
    """檢查並安裝 yt-dlp"""
    try:
        import yt_dlp
        print("✓ yt-dlp 已安裝")
        return True
    except ImportError:
        print("正在安裝 yt-dlp...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "yt-dlp"])
        print("✓ yt-dlp 安裝完成")
        return True

def download_video(url, output_name=None, output_dir=None):
    """
    下載 YouTube 影片
    
    參數:
        url: YouTube 影片網址
        output_name: 輸出檔案名稱（不含副檔名）
        output_dir: 輸出目錄（預設為當前目錄）
    """
    import yt_dlp
    
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 設定輸出模板
    if output_name:
        output_template = os.path.join(output_dir, f"{output_name}.%(ext)s")
    else:
        output_template = os.path.join(output_dir, "%(title)s.%(ext)s")
    
    # yt-dlp 設定
    ydl_opts = {
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'outtmpl': output_template,
        'merge_output_format': 'mp4',
        'verbose': False,
        'progress_hooks': [progress_hook],
    }
    
    print(f"\n📥 開始下載: {url}")
    print(f"📁 輸出目錄: {output_dir}")
    if output_name:
        print(f"📝 檔案名稱: {output_name}.mp4")
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # 先取得影片資訊
            info = ydl.extract_info(url, download=False)
            print(f"\n🎬 影片標題: {info.get('title', 'Unknown')}")
            print(f"⏱️  影片長度: {info.get('duration', 0)} 秒")
            print(f"👤 上傳者: {info.get('uploader', 'Unknown')}")
            print()
            
            # 開始下載
            ydl.download([url])
            
        # 確認下載的檔案
        if output_name:
            expected_file = os.path.join(output_dir, f"{output_name}.mp4")
            if os.path.exists(expected_file):
                file_size = os.path.getsize(expected_file) / (1024 * 1024)
                print(f"\n✅ 下載完成!")
                print(f"📁 檔案位置: {expected_file}")
                print(f"📊 檔案大小: {file_size:.2f} MB")
                return expected_file
        
        print("\n✅ 下載完成!")
        return True
        
    except Exception as e:
        print(f"\n❌ 下載失敗: {e}")
        return None

def progress_hook(d):
    """下載進度回調"""
    if d['status'] == 'downloading':
        percent = d.get('_percent_str', 'N/A')
        speed = d.get('_speed_str', 'N/A')
        eta = d.get('_eta_str', 'N/A')
        print(f"\r⬇️  下載中: {percent} | 速度: {speed} | 剩餘時間: {eta}    ", end='', flush=True)
    elif d['status'] == 'finished':
        print(f"\r✓ 下載完成，正在處理...                                      ")

def main():
    """主函數"""
    import argparse
    
    parser = argparse.ArgumentParser(description='YouTube 影片下載工具')
    parser.add_argument('url', nargs='?', help='YouTube 影片網址')
    parser.add_argument('-o', '--output', help='輸出檔案名稱（不含副檔名）')
    parser.add_argument('-d', '--dir', help='輸出目錄')
    
    args = parser.parse_args()
    
    # 檢查並安裝 yt-dlp
    check_and_install_ytdlp()
    
    if args.url:
        download_video(args.url, args.output, args.dir)
    else:
        # 互動模式
        print("\n=== YouTube 影片下載工具 ===\n")
        url = input("請輸入 YouTube 影片網址: ").strip()
        if not url:
            print("❌ 未輸入網址")
            return
        
        output_name = input("請輸入輸出檔案名稱（直接按 Enter 使用原始標題）: ").strip()
        if not output_name:
            output_name = None
        
        download_video(url, output_name)

if __name__ == "__main__":
    main()
