"""Explore standardized geometry with training-only principal components."""
import numpy as np
from pictoglyphml.experiments import geometry_analysis as g

NOTES = ['Fit and display only proposed training rows; no validation or test tuning.', 'Complete cases only. Constant columns are removed after checking missingness. Scaling uses the sample standard deviation.', 'PCA describes variance, not sign identity or causal importance. Component signs are arbitrary; tied eigenvalues can rotate.', 'Repeated signs within images are not independent. Partitions and labels remain provisional.']


def run(spatial, partitions, output):
    """Create scree plots, loading charts and source-linked component scores."""
    lines, groups, plan, hashes = g.load(spatial, partitions)
    details = {}
    with g.output_directory(output, (spatial,partitions)) as directory:
        charts = g.FigureCollection(directory)
        for level in ('sign','line'):
            rows,z,mask,fields,means,scales = g.training_matrix(lines,groups,plan,level)
            scores,vectors,eigen,ratio = g.pca(z)
            names = [f'PC{i+1}' for i in range(len(ratio))]
            cumulative = np.cumsum(ratio)
            g.write_csv(directory/f'{level}_variance.csv',[dict(component=n,eigenvalue=float(e),explained_fraction=float(r),cumulative_fraction=float(c)) for n,e,r,c in zip(names,eigen,ratio,cumulative)],['component','eigenvalue','explained_fraction','cumulative_fraction'])
            g.write_csv(directory/f'{level}_loadings.csv',[dict(feature=f,component=n,weight=float(vectors[i,j]),correlation_loading=float(vectors[i,j]*np.sqrt(eigen[i]))) for j,f in enumerate(fields) for i,n in enumerate(names)],['feature','component','weight','correlation_loading'])
            g.write_csv(directory/f'{level}_scaling.csv',[dict(feature=f,mean=float(m),sample_sd=float(s)) for f,m,s in zip(fields,means,scales)],['feature','mean','sample_sd'])
            selected = [r for r,keep in zip(rows,mask) if keep]
            ids = ['row_id','line_id','image_sha256','difficulty','partition']
            g.write_csv(directory/f'{level}_scores.csv',[{**g.identity(r,level),**dict(zip(names,map(float,s)))} for r,s in zip(selected,scores)],ids+names)
            g.write_csv(directory/f'{level}_excluded.csv',[g.identity(r,level) for r,keep in zip(rows,mask) if not keep],ids)
            charts.bars(f'{level}_scree',f'{level.title()} explained variance',names,{'Variance (%)':(ratio*100).tolist()},'Explained variance (%)','Training complete cases only.',xlabel='Component')
            charts.lines(f'{level}_cumulative',f'{level.title()} cumulative variance',{'Cumulative':(list(range(1,len(ratio)+1)),(cumulative*100).tolist())},'Components retained','Explained variance (%)')
            charts.bars(f'{level}_loadings',f'{level.title()} leading component weights',fields,{n:vectors[i].tolist() for i,n in enumerate(names[:3])},'Component weight','Component weights, not causal importance.',xlabel='Feature')
            if len(names)>=2:
                g.scatter_groups(charts,f'{level}_difficulty',f'{level.title()} PCA by difficulty',scores[:,:2],[r['difficulty'] for r in selected],f'PC1 ({ratio[0]:.1%})',f'PC2 ({ratio[1]:.1%})','Colour is the existing geometry difficulty heuristic, not independently validated labels.')
                image_counts = {image:sum(r['image_sha256']==image for r in selected) for image in set(r['image_sha256'] for r in selected)}
                top = sorted(image_counts,key=lambda x:(-image_counts[x],x))[:8]
                g.scatter_groups(charts,f'{level}_images',f'{level.title()} PCA by image group',scores[:,:2],[r['image_sha256'][:12] if r['image_sha256'] in top else 'Other images' for r in selected],'PC1','PC2','Eight most represented exact-image groups; all other groups combined.')
            details[level] = dict(training_rows=len(rows),complete_rows=int(mask.sum()),excluded_rows=int((~mask).sum()),features=fields,constant_features=[f for f in g.features.VIF_FIELDS[level] if f not in fields],components_95_percent=int(np.searchsorted(cumulative,.95)+1),explained_variance=ratio.tolist())
        return g.finish(directory,charts,'MEH_PCA',hashes,NOTES,details,__file__)


if __name__ == '__main__':
    g.cli(run,__doc__)
