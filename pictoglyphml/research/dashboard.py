from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path

from pictoglyphml.research.catalogue import open_snapshot, summary


def snapshots(root):
    result = []
    for path in sorted((Path(root) / 'snapshots').glob('*/status.json'), reverse=True):
        try:
            state = json.loads(path.read_text())
            if state['state'] == 'COMPLETED':
                result.append(path.parent.name)
        except (OSError, ValueError, KeyError):
            continue
    return result


def query(db, sql, params=()):
    return [dict(row) for row in db.execute(sql, params)]


def main():
    import streamlit as st
    parser = argparse.ArgumentParser()
    parser.add_argument('--research-root', type=Path, required=True)
    args = parser.parse_args()
    st.set_page_config(page_title='PictoGlyph Research', layout='wide')
    st.title('PictoGlyph research overview')
    ids = snapshots(args.research_root)
    if not ids:
        st.warning('No completed catalogue snapshots. Run the scan command first.')
        return
    selected = st.sidebar.selectbox('Snapshot', ids)
    with closing(open_snapshot(args.research_root, selected)) as db:
        report = summary(db)
        st.caption('Read-only snapshot. Files, annotation rows and logical dataset records are not interchangeable. Counts may overlap.')
        files = sum(row['files'] for row in report['physical_files'])
        cols = st.columns(4)
        cols[0].metric('Physical files', f'{files:,}')
        cols[1].metric('Source duplicate groups', f"{report['exact_duplicate_groups']:,}")
        cols[2].metric('Experiment records', sum(row['runs'] for row in report['runs']))
        cols[3].metric('Scan issues', sum(row['count'] for row in report['issues']))
        overview, assets, metadata, quality, runs, history, issues = st.tabs(['Sources', 'Files', 'Metadata', 'Quality and duplicates', 'Experiments', 'Snapshots', 'Issues'])
        with overview:
            st.subheader('Source payloads by format')
            st.dataframe(report['source_formats'], use_container_width=True)
            totals = query(db, "SELECT source_id,sum(bytes) AS bytes,count(*) AS files FROM assets WHERE role='source_payload' GROUP BY source_id ORDER BY files DESC")
            if totals:
                st.bar_chart(totals, x='source_id', y='files')
            st.dataframe(report['physical_files'], use_container_width=True)
            st.subheader('Declared dataset definitions (not individual asset rights)')
            st.dataframe(query(db, 'SELECT * FROM datasets ORDER BY source_id'), use_container_width=True)
        with assets:
            source_ids = [r[0] for r in db.execute('SELECT source_id FROM datasets ORDER BY source_id')]
            source = st.selectbox('Source', ['All', *source_ids])
            fmt = st.selectbox('Format', ['All', *[r[0] for r in db.execute('SELECT DISTINCT format FROM assets ORDER BY format')]])
            role = st.selectbox('Role', ['All', 'source_payload', 'archive', 'acquisition_metadata', 'derived', 'unclassified'])
            conditions, params = [], []
            for col, val in [('source_id', source), ('format', fmt), ('role', role)]:
                if val != 'All':
                    conditions.append(f'{col}=?')
                    params.append(val)
            where = ' WHERE ' + ' AND '.join(conditions) if conditions else ''
            count = db.execute('SELECT count(*) FROM assets' + where, params).fetchone()[0]
            st.write(f'{count:,} matching files')
            page = st.number_input('Page (500 files)', min_value=1, max_value=max(1, (count + 499) // 500), value=1)
            st.dataframe(query(db, 'SELECT * FROM assets' + where + ' ORDER BY path LIMIT 500 OFFSET ?', [*params, (page - 1) * 500]), use_container_width=True)
        with metadata:
            st.dataframe(report['observations'], use_container_width=True)
            manifests = [r[0] for r in db.execute('SELECT DISTINCT manifest FROM observations ORDER BY manifest')]
            if manifests:
                manifest = st.selectbox('Manifest (analyse separately to avoid overlapping records)', manifests)
                field = st.selectbox('Field', ['script', 'language', 'material', 'region', 'period', 'label', 'representation', 'rights', 'label_status', 'inferred_material', 'inferred_status'])
                counts = query(db, f"SELECT coalesce(nullif({field},''),'[missing]') AS category,count(*) AS rows FROM observations WHERE manifest=? GROUP BY category ORDER BY rows DESC", [manifest])
                st.dataframe(counts, use_container_width=True)
                if counts:
                    st.bar_chart(counts[:30], x='category', y='rows')
                st.caption('Source fields and inferred material are separate. Unknown values are preserved. Top 30 displayed in chart; full distribution above.')
        with quality:
            st.subheader('Raster inspection by source')
            st.dataframe(query(db, "SELECT source_id,count(width) AS dimensions_read,count(contrast) AS quality_measured,avg(width) AS mean_width,avg(height) AS mean_height,avg(contrast) AS mean_contrast,avg(edge_energy) AS mean_edge_energy FROM assets WHERE role IN ('source_payload','unclassified') GROUP BY source_id"), use_container_width=True)
            st.caption('Contrast and edge energy are thumbnail heuristics, not validated blur or damage classifiers.')
            st.subheader('Exact byte duplicates (source payloads only)')
            st.dataframe(query(db, 'SELECT * FROM duplicate_files ORDER BY copies DESC LIMIT 1000'), use_container_width=True)
            digest = st.text_input('SHA-256 to inspect matching paths')
            if digest:
                st.dataframe(query(db, 'SELECT path,source_id,role FROM assets WHERE sha256=?', [digest]), use_container_width=True)
        with runs:
            st.dataframe(query(db, 'SELECT run_id,state,started_at,updated_at,fingerprint,tensorboard_path FROM experiments ORDER BY started_at DESC'), use_container_width=True)
            st.subheader('Validation metrics by comparable cohort')
            cohort_list = [r[0] for r in db.execute("SELECT DISTINCT cohort FROM experiment_metrics WHERE partition='validation' AND cohort IS NOT NULL ORDER BY cohort")]
            if cohort_list:
                cohort = st.selectbox('Cohort', cohort_list)
                st.dataframe(query(db, "SELECT e.run_id,m.method,m.metric,m.value FROM experiment_metrics m JOIN experiments e USING(location) WHERE m.partition='validation' AND m.cohort=? AND e.state='COMPLETED' ORDER BY m.metric,m.value DESC", [cohort]), use_container_width=True)
            with st.expander('Held-out test results (not for model selection)'):
                st.dataframe(query(db, "SELECT e.run_id,m.method,m.metric,m.value,m.cohort FROM experiment_metrics m JOIN experiments e USING(location) WHERE m.partition='test' AND e.state='COMPLETED'"), use_container_width=True)
        with history:
            timeline = []
            for snapshot in reversed(ids):
                with closing(open_snapshot(args.research_root, snapshot)) as previous:
                    timeline.append({'snapshot': snapshot, 'source_files': previous.execute("SELECT count(*) FROM assets WHERE role='source_payload'").fetchone()[0], 'duplicate_groups': previous.execute('SELECT count(*) FROM duplicate_files').fetchone()[0], 'observations': previous.execute('SELECT count(*) FROM observations').fetchone()[0]})
            st.dataframe(timeline, use_container_width=True)
            st.line_chart(timeline, x='snapshot', y='source_files')
        with issues:
            st.dataframe(query(db, 'SELECT stage,count(*) AS count FROM issues GROUP BY stage'), use_container_width=True)
            st.dataframe(query(db, 'SELECT * FROM issues ORDER BY stage,path LIMIT 2000'), use_container_width=True)
            st.caption('First 2,000 issues shown. Full issue table available via CSV export.')


if __name__ == '__main__':
    main()
