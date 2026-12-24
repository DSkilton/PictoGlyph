import {sampleRecords as records} from './sampleRecords.js';
import {metadata} from './collection.js';

const copy=value=>structuredClone(value);
const specialisms=[{id:1,name:'Ancient writing systems'},{id:2,name:'Digital heritage'},{id:3,name:'Epigraphy'}];
const example={field:'material',proposedValue:'clay',rationale:'Fictional example for testing the contribution workflow.',confidence:'MODERATE',citations:[{citation:'Fictional example source',locator:'Example 1'}]};
const deny=async()=>{throw new Error('Sample workspace has no real accounts. Exit the sample to sign in.');};
const fail=message=>{throw new Error(message);};

export function createDemoClient() {
    let profile={id:1,displayName:'Demo researcher',institution:'Fictional institution',email:'demo@example.invalid',orcid:null,biography:'Sample session only.'};
    let selected=[],next=3;
    function record(id) {return records.find(r=>r.id===Number(id))||fail('Sample observation unavailable');}
    function draftRow(id,observation,field,draft,state) {
        return {...copy(draft),id,observationId:observation.id,sourceObservationId:observation.sourceObservationId,sourceRevision:observation.sourceRevision,releaseKey:observation.releaseKey,field,state,revision:1,version:0,reviews:[]};
    }
    const mine=[draftRow(1,records[0],'material',example,'DRAFT')];
    const reviews=[draftRow(2,records[2],'material',example,'SUBMITTED')];
    function find(rows,id,version) {
        const row=rows.find(r=>r.id===Number(id))||fail('Sample contribution unavailable');
        if(row.version!==version)fail('Sample contribution has changed');
        return row;
    }
    function state(row,allowed,nextState) {
        if(!allowed.includes(row.state))fail('This sample state transition is unavailable');
        row.state=nextState;row.version++;
        return copy(row);
    }
    return {
        me:async()=>copy({profile,roles:['ROLE_RESEARCHER','ROLE_REVIEWER']}),
        logout:async()=>{},
        specialisms:async()=>copy(specialisms),
        selected:async()=>copy(specialisms.filter(s=>selected.includes(s.id))),
        profile:async data=>{profile={...profile,displayName:data.displayName,orcid:data.orcid,biography:data.biography};selected=copy(data.specialismIds);},
        catalogue:async({script,missingField}={})=>({
            releaseId:1, nextAfterId:null,
            observations:copy(records.filter(r=>(!script||script.toLowerCase()===r.scriptKey)&&(!missingField||metadata(r,missingField)==null)))
        }),
        observation:async id=>copy(record(id)),
        image:id=>'/assets/signs/'+record(id).symbolCode.toLowerCase()+'.svg',
        mine:async()=>({contributions:copy(mine),nextAfterId:null}),
        pending:async()=>({contributions:copy(reviews.filter(r=>r.state==='SUBMITTED')),nextAfterId:null}),
        create:async data=>{const row=draftRow(next++,record(data.observationId),data.field,data.draft,'DRAFT');mine.push(row);return copy(row);},
        revise:async(id,data)=>{const row=find(mine,id,data.expectedVersion);if(!['DRAFT','CHANGES_REQUESTED'].includes(row.state))fail('Sample draft cannot be edited');Object.assign(row,copy(data.draft),{state:'DRAFT',revision:row.revision+1,version:row.version+1});return copy(row);},
        submit:async(id,version)=>state(find(mine,id,version),['DRAFT'],'SUBMITTED'),
        withdraw:async(id,version)=>state(find(mine,id,version),['DRAFT','CHANGES_REQUESTED','SUBMITTED'],'WITHDRAWN'),
        review:async(id,data)=>{const row=find(reviews,id,data.expectedVersion);if(!['ACCEPTED','REJECTED','CHANGES_REQUESTED','DISPUTED'].includes(data.decision)||!data.reason?.trim())fail('Select a decision and give a reason');state(row,['SUBMITTED'],data.decision);row.reviews.push({decision:data.decision,reason:data.reason,revision:row.revision,createdAt:new Date().toISOString()});return copy(row);},
        login:deny,register:deny,verify:deny,resend:deny,requestReset:deny,reset:deny
    };
}
