export const fields=['script','language','symbol_identity','style','material','region','site','period','dynasty','culture','date_from','date_to','source_date_text','source_country','source_region','geography_type','excavation','recording_institution','title','object_type','source_inscription_id','cultural_context','trade_route','trade_good'];

export const label=value=>String(value||'Unknown').replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());
export const valueText=value=>value==null?'Not recorded':typeof value==='object'?JSON.stringify(value):String(value);

export function proposedValue(field,value,unknown=false) {
    if (!fields.includes(field)) throw new Error('Select a metadata field.');
    if (unknown) return null;
    if (!value.trim()) throw new Error('Enter a proposed value or mark it unknown.');
    if (field==='date_from'||field==='date_to') {
        if (!/^-?\d+$/.test(value.trim()) || !Number.isSafeInteger(Number(value)) || Number(value)<-2147483648 || Number(value)>2147483647) throw new Error('Enter a signed integer year (negative for BCE).');
        return Number(value);
    }
    return value.trim();
}
