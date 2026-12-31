"""生成 A4 横向标定棋盘矢量 PDF，仅使用 Python 标准库。"""
import argparse
import math
import os
from pathlib import Path
import tempfile


WIDTH, HEIGHT = 297., 210.  # A4 landscape, millimetres


def pt(mm):
    return f'{mm*72/25.4:.6f}'


def page(cols, rows, square):
    if min(cols, rows) < 4 or not math.isfinite(square) or square <= 0:
        raise ValueError('内角点列数、行数均需至少为 4，格长必须为有限正数')
    if (cols+1)*(rows+1) > 100000:
        raise ValueError('此棋盘超过十万个方格，请检查内角点行列数')
    w, h = (cols+1)*square, (rows+1)*square
    # Reserve 10 mm on both sides and below for print instructions and scale bars.
    # Leave another half-square (at least 10 mm) clear around the entire target.
    white = max(10., square/2)
    if w + 2*white > WIDTH-20+1e-9 or h + 2*white > HEIGHT-10+1e-9:
        raise ValueError(f'{w:g} × {h:g} mm 棋盘加白边超出 A4 横向可用区域。'
                         '可减少行列数或调整格长后重试，不会自动缩放')
    left, bottom = (WIDTH-w)/2, 10+(HEIGHT-10-h)/2
    ops = ['0 g 0 G']
    for j in range(rows+1):
        for i in range(j % 2, cols+1, 2):
            ops.append(f'{pt(left+i*square)} {pt(bottom+j*square)} {pt(square)} {pt(square)} re f')

    def text(x, y, message, vertical=False):
        basis = '0 1 -1 0' if vertical else '1 0 0 1'
        ops.append(f'BT /F1 8 Tf {basis} {pt(x)} {pt(y)} Tm ({message}) Tj ET')

    def line(x, y, a, b):
        ops.append(f'{pt(x)} {pt(y)} m {pt(a)} {pt(b)} l S')

    # The centres of the two terminal ticks are exactly 100 mm apart.
    ops.append('0.55 w 0 J')
    line(98.5, 7.5, 198.5, 7.5)
    line(289.5, 55, 289.5, 155)
    for x in (98.5, 198.5):
        line(x, 6, x, 9)
    for y in (55, 155):
        line(288, y, 291, y)
    text(9, 21, f'RM27    /    A4     {cols} x {rows} INNER CORNERS     {square:g} mm SQUARES', True)
    text(290.5, 160, '100 mm', True)
    text(23.5, 6.5, 'PRINT AT 100%   /   ACTUAL SIZE   /   NO FIT')
    text(204, 6.5, '100 mm   /   CHECK BOTH AXES')
    return ('\n'.join(ops)+'\n').encode('ascii')


def pdf(cols, rows, square):
    stream = page(cols, rows, square)
    objects = [
        b'<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>',
        b'<< /Type /Pages /Count 1 /Kids [3 0 R] >>',
        (f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pt(WIDTH)} {pt(HEIGHT)}] '
         '/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>').encode('ascii'),
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>',
        f'<< /Length {len(stream)} >>\nstream\n'.encode('ascii') + stream + b'endstream',
    ]
    data = bytearray(b'%PDF-1.7\n%\xe2\xe3\xcf\xd3\n')
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f'{i} 0 obj\n'.encode('ascii') + obj + b'\nendobj\n')
    start = len(data)
    count = len(objects)+1
    data.extend(f'xref\n0 {count}\n0000000000 65535 f \n'.encode('ascii'))
    for pos in offsets:
        data.extend(f'{pos:010d} 00000 n \n'.encode('ascii'))
    data.extend(f'trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n'.encode('ascii'))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='新的 PDF 输出路径')
    parser.add_argument('--cols', type=int, default=9, help='内角点列数，默认 9')
    parser.add_argument('--rows', type=int, default=6, help='内角点行数，默认 6')
    parser.add_argument('--square-mm', type=float, default=25., help='格长，默认 25 mm')
    args = parser.parse_args()
    out = args.output
    try:
        if out.suffix.lower() != '.pdf':
            raise ValueError('输出扩展名必须为 .pdf')
        data = pdf(args.cols, args.rows, args.square_mm)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=out.parent) as tmp:
            tmp.write(data)
            tmp.flush()
            os.link(tmp.name, out)
    except FileExistsError:
        parser.error('文件已存在，不会覆盖。请指定新路径')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f'已生成 {out}，内角点 {args.cols} × {args.rows}，方格 {args.cols+1} × {args.rows+1}，'
          f'格长 {args.square_mm:g} mm。')
    print('使用 A4 横向、实际大小 100% 打印，关闭适合页面和无边距放大。'
          '用直尺核对横纵两条线的端刻度中心距均为 100 mm，量取实际格长并将棋盘贴平。')


if __name__ == '__main__':
    main()
