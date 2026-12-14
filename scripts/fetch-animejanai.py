"""Fetch only the documented ONNX member, verify before publishing, never replace user files."""
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request
import zipfile

NAME = '2x_AnimeJaNai_HD_V3_SuperUltraCompact.onnx'
ARCHIVE = '2x_AnimeJaNai_HD_V3_ModelsOnly'
URL = f'https://github.com/the-database/mpv-AnimeJaNai/releases/download/3.0.0/{ARCHIVE}.zip'
DIGEST = 'f6bbfbed502b8d300ee9d678d2c277d4b56235c36d053c3a1a41be060c54c0e6'


def verify(data):
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError(f'Invalid SHA-256 for {NAME}. Check the official download.')


def fetch(folder):
    target = folder / NAME
    if target.exists():
        with target.open('rb') as f:
            verify(f.read(1024*1024))
        return
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)/NAME
        with tempfile.TemporaryFile() as stream:
            with urllib.request.urlopen(URL, timeout=60) as response:
                if not response.url.startswith('https://'):
                    raise ValueError('HTTPS required')
                while chunk := response.read(1 << 20):
                    stream.write(chunk)
                    if stream.tell() > 512 << 20:
                        raise ValueError('Oversized archive')
            with zipfile.ZipFile(stream) as archive:
                member = archive.getinfo(f'{ARCHIVE}/{NAME}')
                if member.file_size > 1 << 20:
                    raise ValueError('Oversized ONNX')
                data = archive.read(member)
        verify(data)
        path.write_bytes(data)
        os.link(path, target)


if __name__ == '__main__':
    fetch(Path(__file__).resolve().parents[1]/'models')
    print(f'OK {NAME} {DIGEST}')
