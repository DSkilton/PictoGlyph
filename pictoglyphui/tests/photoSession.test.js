import test from 'node:test';
import assert from 'node:assert/strict';
import {availableModel,linkedStudy,photoAttempt,attemptOutcome} from '../collaboration/src/photoSession.js';
import {centreCrop,fitImage,validatePrediction} from '../collaboration/src/imageMatcher.js';

const version='0123456789abcdef';
const info={ready:true,script:'Hiragana',model:'GlyphCNN',version,classes:4,labels:['a','b','c','d']};
const candidates=[{label:'a',score:.6},{label:'c',score:.2},{label:'b',score:.1}];
const study={id:'model',export:{format:'pictoglyph-glyphcnn-rgb64-v1',modelSha256:version+'f'.repeat(48)}};

test('only matching export evidence is linked to a ready model',()=>{
    const model=availableModel(info);
    assert.equal(availableModel({...info,classes:5}),null);
    assert.equal(availableModel({...info,labels:['a','a','b','c']}),null);
    assert.equal(availableModel({...info,ready:false}),null);
    assert.equal(linkedStudy({archive:[study]},model),study);
    assert.equal(linkedStudy({archive:[study]},{...model,version:'012345'}),null);
    assert.equal(linkedStudy({archive:[study]},{...model,version:'1'.repeat(16)}),null);
    assert.equal(linkedStudy({},model),null);
    assert.equal(linkedStudy(null,null),null);
    assert.throws(()=>validatePrediction(model,{...model,candidates:[...candidates.slice(0,2),{label:'outside',score:.1}]}));
});

test('fit does not crop portrait or landscape signs',()=>{
    assert.equal(fitImage({width:20,height:80}).zoom,25);
    assert.equal(fitImage({width:80,height:20}).zoom,25);
    assert.deepEqual(fitImage({width:100,height:100}),centreCrop);
});

test('attempts distinguish errors, unlabelled examples, misses and candidate ranks and omit extra fields',()=>{
    const item=(expected,error)=>photoAttempt({...info,private:'secret'},'Camera',expected,{...centreCrop,raw:'secret'},
        error?null:candidates.map(candidate=>({...candidate,private:'secret'})),error);
    assert.equal(attemptOutcome(item('c')),'Rank 2');
    assert.equal(attemptOutcome(item('d')),'Outside top 3');
    assert.equal(attemptOutcome(item('')),'Unlabelled');
    assert.equal(attemptOutcome(item('a','No contrast')),'Error');
    assert.doesNotMatch(JSON.stringify(item('b')),/secret|labels|private/);
});
