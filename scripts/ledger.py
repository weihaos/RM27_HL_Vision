"""Rebuild the per-commit development ledger and nondominated source list."""
from pathlib import Path
import csv,json
root=Path('results')
def read(f): return json.loads(f.read_text())
def perf(path):
    with path.open() as fp:
        rows=[x for x in csv.DictReader(fp) if x['stage']=='total']
    assert len(rows)==4 and all(int(x['calls'])>=10000 and int(x['warmup'])>=300 for x in rows)
    row,=[x for x in rows if x['round']=='all']
    return {k:float(row[k]) for k in ('mean_ms','p50_ms','p95_ms','p99_ms','max_ms','throughput_fps')}
def collect(i,raw):
    id=f'E{i:02}'
    mode='bayer' if raw else 'bgr'
    suffix='_bayer' if raw else ''
    folder=root/id
    def metric(n):
        name=n+suffix+'.json'
        seq=root/'seq'/id/name
        # Red-3 is always sequential. The old and new dev packs match byte for byte.
        if not seq.exists() and n not in ['red-3','dev_pack']:raise FileNotFoundError(seq)
        return read(seq if seq.exists() else folder/name)
    ds=[metric(n) for n in ('red-3','dev_pack','wide_pack')]
    t,fp,fn,loc=[sum(s[k] for s in ds) for k in ('tp','fp','fn','localized')]
    assert t+fn==180
    ref=metric('dev_refs')
    item=dict(version=id,mode=mode,commit=(folder/'commit.txt').read_text().strip(),
              tp=t,fp=fp,fn=fn,localized=loc,precision=t/(t+fp) if t+fp else None,
              recall=t/180,f1=2*t/(2*t+fp+fn),classification=t/loc if loc else None,
              corners=ref['corner_points']//4,px=ref['mean_corner_px'],
              failures=[e for s in ds for e in s['errors']],
              **perf(folder/f'controlled_{mode}.csv'))
    if not(raw and i==11):item['initial']=perf(folder/'speed.csv')
    return item
def vector(r):
    return [-r['f1'],-r['classification'],-r['corners'],r['px'],r['p50_ms'],r['p95_ms'],r['p99_ms']]
def better(q,r):
    a,b=vector(q),vector(r)
    return all(x<=y for x,y in zip(a,b)) and a!=b
def pct(q):return '—' if q is None else f'{q:.2%}'
def time(q):return '—' if q is None else f'{q:.3f}'
def emit(t=''):lines.append(t)
lines=['# 逐版实验记录','','[结构、失败原因与下一步](iterations.md) · [首次选版](selection.md) · [Bayer 补测](bayer.md) · [BGR 补测](extension.md)','',
'实拍开发集共 127 帧、180 块可读板。由 red-3 的 47 帧、dev 的 48 帧及 wide 的 32 帧组成。IoU 至少 0.5 且颜色和类别均匹配计 TP。错类同时计 FP 和 FN。分类率按定位匹配数计算。角点列为外部开发参考中匹配板数与所匹配角点的平均欧氏距离，单位 px。标签、计时、输出数量分别核算。未用留出测试或合成数据计算前沿。','',
'早期 FFmpeg 随机 seek 在个别位置与顺序解码不符。wide 和外部 refs 使用 results/seq 重新打包并用各版二进制重放的结果。dev 的两次打包逐像素一致。最初的逐版 JSON、速度与搜索表作为历史保留。E14 未通过用例，零输出使部分指标无定义。','',
'计时统一用本机 CPU 8 单线程，1280×720 全图双色，red-3 前 96 帧循环。每版 3 轮，每轮预热 300 次、实测 10000 次。controlled 文件汇总时间单位为 ms，列出实测吞吐率。其它核心偶有编译和转码工作，温度与频率未锁定。初测使用不同核心和负载，数值单列。详见各版结果目录与六阶段 CSV。','',
'★ 为观测前沿。按输入格式分别最大化 F1、分类率和角点匹配数，最小化平均角点误差、P50、P95 和 P99。E14 不参与。帕累托成员并非都适用于部署，最终选择依据预先登记的验证集规则。完整错误帧号和未舍入数值见 [pareto.json](../results/pareto.json)。']
allrows=[]
for mode,ids in [('BGR8',list(range(1,12))+[18,19,20]),('模拟 BayerRG8',range(11,18))]:
    rows=[collect(i,mode!='BGR8') for i in ids]
    emit();emit('## '+mode);emit()
    emit('|版本|提交|TP/FP/FN|精确率|召回率|F1|分类率|角点板数/误差|首例源与帧|')
    emit('|---|---|---:|---:|---:|---:|---:|---:|---|')
    for r in rows:
        r['frontier']=r['version']!='E14' and not any(better(q,r) for q in rows if q['version']!='E14')
        err=' '.join(map(str,r['failures'][0][:3])) if r['failures'] else '无'
        emit('|'+('★ ' if r['frontier'] else '')+'[{version}](../results/{version})|{commit:.7}|{tp}/{fp}/{fn}|'.format(**r)+
             '|'.join(pct(r[k]) for k in ['precision','recall','f1','classification'])+f"|{r['corners']}/{time(r['px'])}|{err}|")
    emit();emit('|版本|均值|P50|P95|P99|最大|FPS|初测 P50/P95/P99|')
    emit('|---|---:|---:|---:|---:|---:|---:|---|')
    for r in rows:
        init='/'.join(time(r['initial'][k+'_ms']) for k in ('p50','p95','p99')) if 'initial' in r else '见首次矩阵'
        emit('|'+r['version']+'|'+'|'.join(time(r[k+'_ms']) for k in ('mean','p50','p95','p99','max'))+
             f"|{r['throughput_fps']:.1f}|{init}|")
    allrows+=rows
(root/'pareto.json').write_text(json.dumps(allrows,indent=2))
Path('experiments/README.md').write_text('\n'.join(lines)+'\n')
for r in allrows:
    if r['frontier']:print('pareto-'+r['mode']+'-'+r['version'].lower(),r['commit'])
