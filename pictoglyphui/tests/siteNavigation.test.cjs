const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'public/site-navigation.js'), 'utf8');
class Element {
    constructor(tag) {this.tag = tag; this.children = []; this.attributes = {};}
    setAttribute(k,v) {this.attributes[k]=v;}
    append(...nodes) {this.children.push(...nodes);}
    querySelector(tag) {for(const c of this.children) {if(c.tag===tag) return c; const found=c.querySelector(tag);if(found)return found;} return null;}
}
function render(pathname) {
    const classes = new Map();
    const env = {HTMLElement:Element, location:{pathname}, document:{createElement:tag=>new Element(tag)}, customElements:{get:k=>classes.get(k),define:(k,v)=>classes.set(k,v)}};
    vm.runInNewContext(source,env);
    const instance = new (classes.get('pg-site-navigation'))(); instance.connectedCallback(); instance.connectedCallback();
    return instance;
}
for(const route of ['/', '/review', '/review/', '/library', '/processing', '/learning.html']) test(`consistent links and active route ${route}`, () => {
    const el=render(route); const nav=el.querySelector('nav');
    assert.equal(el.children.length,1);
    assert.deepEqual(nav.children.map(x=>x.href),['/','/review','/library','/processing','/learning.html']);
    assert.deepEqual(nav.children.filter(x=>x.attributes['aria-current']==='page').map(x=>x.href),[route.replace(/\/+$/,'')||'/']);
});
test('all three entrypoints use shared public navigation and styles', () => {
    for(const file of ['index.html','review.html','public/learning.html']) {
        const html=fs.readFileSync(path.join(root,file),'utf8');
        assert.match(html,/<pg-site-navigation><\/pg-site-navigation>/);
        assert.match(html,/href="\/site-navigation.css"/);
        assert.match(html,/src="\/site-navigation.js"/);
    }
    for(const file of ['App.jsx','ResearchPages.jsx']) assert.doesNotMatch(fs.readFileSync(path.join(root,'src',file),'utf8'),/<Navigation\b/);
});
