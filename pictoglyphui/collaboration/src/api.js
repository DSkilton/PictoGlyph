export class ApiError extends Error {
    constructor(status) {
        super(({400:'Please check the submitted information.',401:'Sign in with an approved account.',403:'This action is not permitted.',404:'This record is unavailable.',409:'The record has changed. Refresh before trying again.',429:'Too many requests. Try again later.',503:'This feature is not available yet.'})[status] || 'The collaboration service could not complete this request.');
        this.status=status;
    }
}

export function createClient(fetcher=fetch) {
    async function request(path,options={}) {
        if (!path.startsWith('/api/')) throw new Error('Only same-origin collaboration API requests are permitted');
        const response=await fetcher(path,{...options,credentials:'same-origin',cache:'no-store',redirect:'error',headers:{Accept:'application/json',...options.headers}});
        if (!response.ok) throw new ApiError(response.status);
        if (response.status===204 || response.status===202) return null;
        return response.json();
    }
    async function write(path,payload,method='POST',form=false) {
        const csrf=await request('/api/auth/csrf');
        if (csrf?.headerName!=='X-CSRF-TOKEN' || typeof csrf.token!=='string' || !csrf.token) throw new Error('Missing request protection');
        return request(path,{method,headers:{[csrf.headerName]:csrf.token,'Content-Type':form?'application/x-www-form-urlencoded':'application/json'},body:form?new URLSearchParams(payload):JSON.stringify(payload)});
    }
    function query(path,parameters={},signal) {
        const params=new URLSearchParams(Object.entries(parameters).filter(([,value])=>value!==undefined && value!==null && value!==''));
        return request(path+(params.size?'?'+params.toString():''),{signal});
    }
    return {
        capabilities: signal=>request('/api/auth/capabilities',{signal}),
        me: signal=>request('/api/auth/me',{signal}),
        login: (email,password)=>write('/api/auth/login',{username:email,password},'POST',true),
        logout: ()=>write('/api/auth/logout',{}),
        register: data=>write('/api/auth/register',data),
        verify: code=>write('/api/auth/verify-email',{code}),
        resend: email=>write('/api/auth/resend',{email}),
        requestReset: email=>write('/api/auth/request-reset',{email}),
        reset: (code,password)=>write('/api/auth/reset-password',{code,password}),
        specialisms: signal=>request('/api/auth/specialisms',{signal}),
        selected: signal=>request('/api/auth/profile',{signal}),
        profile: data=>write('/api/auth/profile',data,'PUT'),
        catalogue: (parameters,signal)=>query('/api/catalogue/observations',parameters,signal),
        findings: signal=>request('/api/catalogue/findings',{signal}),
        recogniser: signal=>request('/api/catalogue/recogniser',{signal}),
        recognise: async (crop,signal)=>{
            if (crop.type!=='image/jpeg' || !crop.size || crop.size>220*1024) throw new Error('Please choose a smaller crop.');
            const token=await request('/api/auth/csrf',{signal});
            if (token?.headerName!=='X-CSRF-TOKEN' || !token.token) throw new Error('Missing request protection');
            return request('/api/catalogue/recognise',{signal,method:'POST',headers:{'Content-Type':'image/jpeg','X-CSRF-TOKEN':token.token},body:crop});
        },
        observation: (id,signal)=>request('/api/catalogue/observations/'+encodeURIComponent(id),{signal}),
        image: id=>'/api/catalogue/observations/'+encodeURIComponent(id)+'/image',
        create: data=>write('/api/contributions',data),
        revise: (id,data)=>write('/api/contributions/'+encodeURIComponent(id)+'/revisions',data),
        submit: (id,expectedVersion)=>write('/api/contributions/'+encodeURIComponent(id)+'/submit',{expectedVersion}),
        withdraw: (id,expectedVersion)=>write('/api/contributions/'+encodeURIComponent(id)+'/withdraw',{expectedVersion}),
        mine: (afterId,signal)=>query('/api/contributions/mine',{afterId},signal),
        pending: (afterId,signal)=>query('/api/reviews/pending',{afterId},signal),
        review: (id,data)=>write('/api/reviews/'+encodeURIComponent(id)+'/decision',data)
    };
}

export const api=createClient();
