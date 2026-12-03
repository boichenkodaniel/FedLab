const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert = require('node:assert/strict');
(async () => {
  const browser = await chromium.launch({headless:true, executablePath:process.env.CHROMIUM_EXECUTABLE});
  try {
    const page = await browser.newPage();
    const errors=[];
    page.on('pageerror', e=>errors.push(e.message));
    await page.goto('http://localhost:5173');
    await page.getByRole('button',{name:'＋ Новый эксперимент',exact:true}).click();
    const name='SRP browser '+Date.now();
    await page.getByLabel('Название эксперимента').fill(name);
    await page.getByLabel('Количество раундов').fill('2');
    await page.getByLabel('Локальных эпох').fill('1');
    await page.getByRole('button',{name:'Создать эксперимент',exact:true}).click();
    await page.getByRole('heading',{name,exact:true}).waitFor();
    const id=page.url().split('/').pop();
    await page.getByRole('button',{name:'Начать обучение',exact:true}).click();
    await page.waitForFunction(()=>document.querySelector('a[aria-disabled="false"][href$="/export/model"]'),{},{timeout:30000});
    const response=await page.request.get(`http://localhost:8000/api/experiments/${id}`);
    assert.equal((await response.json()).status,'COMPLETED');
    console.log('PASS: form, start, polling, completed exports');
    const create=await page.request.post('http://localhost:8000/api/experiments',{data:{name:'SRP second '+Date.now()}});
    const second=await create.json();
    await page.getByRole('button',{name:'← Все эксперименты',exact:true}).click();
    await page.getByRole('button').filter({hasText:name}).waitFor();
    await page.route(`**/api/experiments/${id}`,async route=>{
      await new Promise(resolve=>setTimeout(resolve,1500));
      try {await route.continue();} catch {}
    });
    await page.getByRole('button').filter({hasText:name}).click();
    await page.getByRole('button',{name:'← Все эксперименты',exact:true}).click();
    await page.getByRole('button').filter({hasText:second.name}).click();
    await page.getByRole('heading',{name:second.name,exact:true}).waitFor();
    await page.waitForTimeout(2000);
    assert.equal(await page.getByRole('heading',{name:second.name,exact:true}).count(),1);
    assert.deepEqual(errors,[]);
    console.log('PASS: delayed previous response cannot replace selected detail');
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
