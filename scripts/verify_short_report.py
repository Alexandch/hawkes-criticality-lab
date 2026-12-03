"""Verify the concise edition and byte-exact archive without large raw inputs."""
from __future__ import annotations
import csv,hashlib,json,re,zipfile
from pathlib import Path


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    full=json.loads((root/'reproducibility/full_report_archive.json').read_text(encoding='utf-8'))
    archive=root/full['archive'];assert digest(archive)==full['archive_sha256']
    with zipfile.ZipFile(archive) as handle:
        assert handle.testzip() is None and set(handle.namelist())==set(full['files'])
        for name,record in full['files'].items():
            content=handle.read(name);assert len(content)==record['bytes'] and hashlib.sha256(content).hexdigest()==record['sha256']
        original=handle.read('full_report/README.md').decode('utf-8')
    historical=json.loads((root/'output/pdf/r16_build.json').read_text(encoding='utf-8'))
    assert full['pages']==70 and historical['output_sha256']==full['files']['full_report/hawkes_criticality_report.pdf']['sha256']
    build=json.loads((root/'output/pdf/short_report_build.json').read_text(encoding='utf-8'))
    source=json.loads((root/'report/short_report.json').read_text(encoding='utf-8'))
    pages = len(source['pages'])
    assert build['pages'] == source['expected_pages'] == pages
    assert build['full_edition_pages']==70 and not build['experimental_results_changed']
    assert build['readme_sha256']==digest(root/'README.md')
    assert build['output_sha256']==digest(root/'output/pdf/hawkes_criticality_report.pdf')
    assert build['builder_sha256']==digest(root/'scripts/build_short_report.py')
    assert build['archive_sha256']==digest(archive)
    for name,value in build['source_sha256'].items():assert digest(root/name)==value,name
    page_numbers = list(range(1, pages + 1))
    assert [r['page'] for r in build['sections']] == page_numbers
    text=(root/'README.md').read_text(encoding='utf-8')
    assert len(text.split())==build['readme_words'] and len(text.split())<len(original.split())*.4
    position=0;figure_numbers=[];figure_files=[];equations=[]
    for page in source['pages']:
        needle='#'*page['level']+' '+page['title'];position=text.index(needle,position)+len(needle)
        for block in page['blocks']:
            kind=block['type']
            if kind=='paragraph':position=text.index(block['text'],position)+len(block['text'])
            elif kind=='code':position=text.index(block['text'],position)+len(block['text'])
            elif kind in ('list','references'):
                for item in block['items']:position=text.index(item,position)+len(item)
            elif kind=='figure':
                figure_numbers.append(block['number']);figure_files.append(block['file'])
                needle=f'*Рисунок {block["number"]}. {block["caption"]}*';position=text.index(needle,position)+len(needle)
            elif kind=='equation':equations.append(block['id'])
            elif kind=='table':
                for row in [block['headers']]+block['rows']:
                    needle='| '+' | '.join(row)+' |';position=text.index(needle,position)+len(needle)
            else:raise ValueError(kind)
    assert figure_numbers == list(range(1, 11))
    assert equations == ['poisson_counts', 'hawkes_intensity', 'stationary_mean', 'log_likelihood',
                         'mean_absolute_error', 'cluster_moments', 'changing_intensity', 'warning_horizon', 'excess_threshold']
    saved_equations = json.loads((root/'report/assets/equations_manifest.json').read_text(encoding='utf-8'))
    equation_files = {item['id']: item['file'] for item in saved_equations['equations']}
    assert re.findall(r'<img src="(report/assets/equation_[^"\n]+\.png)"', text) == [equation_files[name] for name in equations]
    assert '$' not in text and len(re.findall(r'(?m)^# ',text))==1
    for phrase in ('Метод максимального правдоподобия (MLE)','Средняя абсолютная ошибка (MAE)',
                   'Доля ложных срабатываний (FPR)','Пример для объяснения, не результат проекта',
                   '8. Короткие ответы для защиты','9. Откуда взяли числа'):
        assert phrase in text,phrase
    assert not re.search(r'\b(?:TP|FP|FN|TN|TPR|NLL|seed|score|train|validation)\b',text)
    for anchor in re.findall(r'\]\(#([^)]+)\)',text):
        titles=[re.sub(r'[^\w\s-]','',page['title'].lower()).replace(' ','-') for page in source['pages']]
        assert anchor in titles,anchor
    figures=json.loads((root/'report/assets/defense_manifest.json').read_text(encoding='utf-8'))
    assert figure_files == [item['file'] for item in figures['assets']]
    assert digest(root/'scripts/render_defense_figures.py')==figures['renderer_sha256']
    for name,value in figures['source_sha256'].items():assert digest(root/name)==value
    for item in figures['assets']:assert digest(root/item['file'])==item['sha256']
    def row(folder,**filters):
        with (root/'results'/folder/'metrics.csv').open(encoding='utf-8',newline='') as handle:rows=list(csv.DictReader(handle))
        matches=[r for r in rows if all(r.get(k)==v for k,v in filters.items())];assert len(matches)==1
        return matches[0]
    r=row('delay_forecast_detector',scenario='primary',role='selected',group='all')
    assert int(r['cells'])==9*4*365 and int(r['positives'])==1497 and int(r['negatives'])==11643
    assert int(r['true_positives'])==290 and int(r['alarms'])==1817 and int(r['false_positives'])==1527
    r=row('selective_austin_detector',scenario='primary',role='selected',group='all')
    assert int(r['cells'])==243*4*9 and int(r['positives'])==935 and int(r['negatives'])==7813
    assert int(r['true_positives'])==48 and int(r['alarms'])==220 and int(r['false_positives'])==172
    assert round(100*48/220,1)==21.8 and round(100*172/220,1)==78.2 and round(100*172/7813,1)==2.2
    basic=row('cad_context_detector',split='reused2026',scenario='primary',method='base_nb',group='all')
    extra=row('cad_context_detector',split='reused2026',scenario='primary',method='cad_nb',group='all')
    assert int(extra['true_positives'])-int(basic['true_positives'])==45
    assert int(basic['false_positives'])==778 and int(extra['false_positives'])==1058
    qa=json.loads((root/'output/pdf/short_report_qa.json').read_text(encoding='utf-8'))
    assert qa['successful'] and qa['pages'] == pages and qa['sha256']==build['output_sha256']
    assert qa['visual_reviewed_pages'] == page_numbers
    return dict(pages=pages,full_pages=70,readme_words=len(text.split()),original_words=len(original.split()),archive_pdf_sha256=historical['output_sha256'])


if __name__=='__main__':print(json.dumps(verify(Path(__file__).resolve().parents[1])))
