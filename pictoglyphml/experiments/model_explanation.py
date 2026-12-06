"""Explain a fitted model's scalar predictions using SHAP."""

import hashlib
import json
import re
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from pictoglyphml.experiments.visualisation_charts import FigureCollection, plt, go


def explain_tabular(predict, background, evaluation, feature_names, output, *, model_sha256, prediction_name, background_partition='train', evaluation_partition='validation', seed=17, permutations=10):
    """Explain one output of a fitted model against a bounded training background.

    The caller supplies the fitted model's prediction function and verified data.
    This function does not load models, select features, fit models or approve data.
    """
    import shap

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if not re.fullmatch(r'[0-9a-f]{64}',model_sha256) or not prediction_name.strip():
        raise ValueError('Supply the model artifact SHA-256 and scalar output name')
    if background_partition!='train' or evaluation_partition not in ('train','validation','test'):
        raise ValueError('Use training-only background and explicitly label evaluation scope')
    if not isinstance(permutations,int) or not 1<=permutations<=100:
        raise ValueError('Permutations must be between 1 and 100')
    features = list(feature_names)
    background, evaluation = np.asarray(background,dtype=np.float64), np.asarray(evaluation,dtype=np.float64)
    if not features or len(features)>100 or len(set(features))!=len(features) or not all(isinstance(v,str) and v.strip() for v in features):
        raise ValueError('Supply 1–100 distinct feature names')
    for data, limit in ((background,100),(evaluation,200)):
        if data.ndim!=2 or data.shape[1]!=len(features) or not 1<=len(data)<=limit or not np.isfinite(data).all():
            raise ValueError('Supply finite matrices with matching features; at most 100 background and 200 evaluation rows')
    def checked_predict(data):
        """Require one finite scalar prediction per input row."""
        values = np.asarray(predict(data),dtype=float)
        if values.shape!=(len(data),) or not np.isfinite(values).all():
            raise ValueError('Prediction function must return one finite scalar per row')
        return values
    expected = checked_predict(evaluation)
    explainer = shap.Explainer(checked_predict,shap.maskers.Independent(background,max_samples=len(background)),algorithm='permutation',feature_names=features,seed=seed)
    result = explainer(evaluation,max_evals=permutations*(2*len(features)+1),silent=True)
    values, base = np.asarray(result.values),np.asarray(result.base_values).reshape(-1)
    if values.shape!=evaluation.shape or base.shape!=(len(evaluation),) or not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError('Unexpected SHAP output shape or non-finite values')
    residual = np.abs(base+values.sum(axis=1)-expected)
    if not np.allclose(base+values.sum(axis=1),expected,rtol=1e-5,atol=1e-6):
        raise ValueError('SHAP additivity check failed; check prediction determinism')
    output.parent.mkdir(parents=True,exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.shap-figures-',dir=output.parent))
    try:
        charts = FigureCollection(temp)
        order = np.argsort(-np.mean(np.abs(values),axis=0))[:20]
        charts.bars('shap_global','Mean absolute SHAP contributions',[features[i] for i in order],{'Mean |SHAP|':np.mean(np.abs(values),axis=0)[order]},prediction_name, 'Association with this model output, not causal evidence. Dependent features can distort attribution.')
        fig, ax = plt.subplots(figsize=(9,5),layout='constrained')
        graph = go.Figure()
        for y,i in enumerate(order[::-1]):
            ax.scatter(values[:,i],np.full(len(values),y),c=evaluation[:,i],cmap='viridis',s=16,alpha=.65)
            graph.add_scatter(x=values[:,i].tolist(),y=[features[i]]*len(values),mode='markers',name=features[i],marker=dict(color=evaluation[:,i].tolist(),colorscale='Viridis',showscale=False),customdata=evaluation[:,i].tolist(),hovertemplate='SHAP=%{x}<br>Feature value=%{customdata}<extra></extra>')
        ax.set(yticks=range(len(order)),yticklabels=[features[i] for i in order[::-1]],xlabel='SHAP contribution',title='SHAP contribution distribution')
        ax.axvline(0,color='grey',linewidth=.8)
        graph.update_layout(xaxis_title='SHAP contribution',showlegend=False)
        charts.save('shap_distribution','SHAP contribution distribution',fig,graph,'Each point is one evaluation example; colours are relative within each feature, not comparable across features.')
        charts.bars('shap_local_first','SHAP contributions — first evaluation row',features,{'Contribution':values[0]},prediction_name,f'Baseline {base[0]:.6g}; predicted {expected[0]:.6g}. First row chosen deterministically, not cherry-picked.')
        np.savez_compressed(temp/'attributions.npz',values=values,base_values=base,predictions=expected,feature_names=np.array(features,dtype=str))
        charts.write_report('Fitted model explanation',[f'Output: {prediction_name}',f'Background: {background_partition} ({len(background)} rows); evaluation: {evaluation_partition} ({len(evaluation)} rows).','Approximate permutation SHAP with independent masking. Caller must establish model provenance and genuine partition membership. No causal claim; do not tune using test explanations.'])
        summary = dict(version='1.0.0',experiment='MODEL_EXPLANATION',created_utc=datetime.now(timezone.utc).isoformat(),model_sha256=model_sha256,prediction_name=prediction_name,feature_names=features,background_partition=background_partition,evaluation_partition=evaluation_partition,background_rows=len(background),evaluation_rows=len(evaluation),background_sha256=hashlib.sha256(background.tobytes()).hexdigest(),evaluation_sha256=hashlib.sha256(evaluation.tobytes()).hexdigest(),seed=seed,permutations=permutations,max_additivity_residual=float(residual.max()),libraries={p:version(p) for p in ('shap','numpy','matplotlib','seaborn','plotly')},code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('visualisation_charts.py'))},figures=charts.figures,limitations=['Model hash and split membership are caller assertions, not independently verified.','Approximate attributions with independent masking may be misleading for correlated features.'],output_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(temp.iterdir()) if p.is_file()})
        (temp/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        if output.exists():
            raise FileExistsError(output)
        temp.rename(output)
        return summary
    finally:
        if temp.exists():
            shutil.rmtree(temp)
