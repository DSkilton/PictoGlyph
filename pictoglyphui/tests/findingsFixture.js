import {questions} from '../collaboration/src/findingsModel.js';

export function examplePack() {
    const example = {dataset:'Practice',metric:'Top 1',n:10,method:'Model',control:'Control',score:0.2,baseline:0.4,gain:-0.2};
    return {
        schemaVersion:1,
        studyReport:{name:'Test',title:'Example report',checkedOn:'Today',status:'Practice',scope:'Fixture',caveat:'Synthetic report.'},
        studies:questions.slice(1).map((row,i) => ({...row, sources:['Test source'],status:i?'complete':'blocked',
            results:i?[{...example}]:[],caveat:'Practice only.'})),
        kuRoSummary:{checks:4,exact:2,tablets:2,score:0.5,control:0.1,date:'Today',source:'Test',edition:'Example',replay:'Example',balanced:['Sample Z','Sample Y']},
        kuRoCases:[
            {id:'a',face:'Sample A',site:'Test',title:'Try a grouping',explanation:'A small test.',interpretation:'One quarter remains.',
                toggle:'Include extra',caution:null,written:20,reference:'Fixture',entries:[
                    {label:'One',amount:14,adjustable:false,included:true},{label:'Extra',amount:5,adjustable:true,included:false}
                ]},
            {id:'b',face:'Sample B',site:'Test',title:'Read only',explanation:'No alternative.',interpretation:'The count is high.',
                toggle:null,caution:'Check the source.',written:25,reference:'Fixture',entries:[
                    {label:'Two',amount:32,adjustable:false,included:true}
                ]}
        ]
    };
}
