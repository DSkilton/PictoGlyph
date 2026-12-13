const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '..', 'pg_met_screening.py'), 'utf8');
const script = source.split('VIEWER = r\'\'\'')[1].split('<script>')[1].split('</script>')[0];
function setup(storage = new Map(), fail = false) {
  const nodes = new Map(), handlers = {};
  function element(id) {
    return {id, value:'', textContent:'', children:[], dataset:{}, parentElement:{}, complete:true, naturalWidth:40, attrs:{}, events:{}, append(b){this.children.push(b);}, setAttribute(k,v){this.attrs[k]=v;}, addEventListener(k,v){this.events[k]=v;}, replaceWith(b){nodes.set(this.id,b);}, focus(){}, click(){}, remove(){}};
  }
  const get = id => {if(!nodes.has(id))nodes.set(id,element(id));return nodes.get(id);};
  get('payload').textContent=JSON.stringify([0,1,2,3].map(i=>({candidate_id:`c${i}`,object_id:`o${i}`,image_sha256:`h${i}`,preview:'test.jpg'})));
  const ctx=vm.createContext({document:{getElementById:get,createElement:()=>element(''),body:element('body')},window:{addEventListener:(k,v)=>handlers[k]=v},localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>{if(fail)throw Error('storage unavailable');storage.set(k,v);}},URL,Blob,setTimeout:()=>{},console});
  vm.runInContext(script,ctx);
  get('reviewer').value='DS';
  const key=(key,other={})=>handlers.keydown({key,preventDefault(){},...other});
  const state=()=>JSON.parse(storage.values().next().value);
  return {get,key,state,storage,ctx};
}
test('explicit selection, Enter and Right save, Left restores previous',()=>{
  const a=setup();
  a.key('Enter'); assert.equal(a.state().reviews.length,0);
  a.key('1');assert.equal(a.state().reviews.length,0);a.key('Enter');assert.equal(a.state().index,1);assert.equal(a.state().reviews[0].decision,'WRITING_VISIBLE');
  a.key('2');a.key('ArrowRight');assert.equal(a.state().index,2);assert.equal(a.state().reviews[1].decision,'NO_WRITING_VISIBLE');
  a.key('ArrowLeft');assert.equal(a.state().index,1);assert.equal(a.get('decisions').children[1].attrs['aria-pressed'],'true');
  a.key('3');a.key('ArrowRight');assert.equal(a.state().reviews[1].decision,'UNCERTAIN');
  a.key('4');a.key('ArrowRight');assert.equal(a.state().reviews[2].decision,'NOT_REVIEWABLE');
  a.key('1');a.key('Enter');assert.equal(a.state().reviews.length,4);assert.equal(a.state().index,3);
  const b=setup(a.storage);assert.equal(b.get('progress').textContent,'4/4 · 4 reviewed');
});
test('ignore keys in text inputs and held keys',()=>{
  const a=setup();a.key('1',{target:{closest:()=>true}});a.key('Enter');assert.equal(a.state().reviews.length,0);a.key('1');a.key('ArrowRight',{repeat:true});assert.equal(a.state().reviews.length,0);
});
test('storage failure prevents advance and leaves export available',()=>{
  const a=setup(new Map(),true);a.key('1');a.key('ArrowRight');assert.equal(a.get('progress').textContent,'1/4 · 1 reviewed');assert.match(a.get('feedback').textContent,/storage failed/);assert.equal(a.get('export').disabled,false);
});
