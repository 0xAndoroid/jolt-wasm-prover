import { chromium, webkit } from 'playwright';

const TIMEOUT = 120_000;

async function run() {
    const engine = process.env['PW_BROWSER'] === 'webkit' ? webkit : chromium;
    const channel = process.env['PW_CHANNEL'];
    const browser = await engine.launch({
        headless: true,
        ...(engine === chromium && channel ? { channel } : {}),
    });
    const context = await browser.newContext();
    const page = await context.newPage();

    page.on('console', msg => {
        process.stderr.write(`[console] ${msg.text()}\n`);
    });

    page.on('pageerror', err => {
        process.stderr.write(`[PAGE ERROR] ${err.message}\n`);
    });

    await page.goto('http://localhost:8080', { waitUntil: 'domcontentloaded' });

    await page.waitForFunction(
        () => document.querySelector('#status')?.classList.contains('ready'),
        undefined,
        { timeout: TIMEOUT },
    );
    console.log('WASM ready');

    await page.click('#page-sha2 .prove-btn');
    console.log('Prove clicked, waiting...');

    const proveResult = await page.waitForFunction(
        () => {
            const problem = document.querySelector('#page-sha2 .trouble');
            const output = document.querySelector('#page-sha2 .output');
            if (problem) return 'ERROR: ' + problem.textContent;
            if (output?.textContent?.match(/Proof generated in/)) return 'PROVED';
            return null;
        },
        undefined,
        { timeout: TIMEOUT },
    );
    const proveStatus = await proveResult.jsonValue();
    console.log(`Prove result: ${proveStatus}`);
    if (proveStatus?.startsWith('ERROR')) {
        await browser.close();
        console.log(`FAILURE: Proving failed: ${proveStatus}`);
        process.exit(1);
    }

    await page.waitForFunction(
        () => !document.querySelector('#page-sha2 .prove-btn')?.matches('[aria-disabled="true"]'),
        undefined,
        { timeout: TIMEOUT },
    );

    const verifyBtn = page.locator('#page-sha2 .verify-btn');
    await verifyBtn.waitFor({ state: 'visible', timeout: TIMEOUT });
    await verifyBtn.click();
    console.log('Verify clicked, waiting...');

    const verifyResult = await page.waitForFunction(
        () => {
            const problem = document.querySelector('#page-sha2 .trouble');
            const output = document.querySelector('#page-sha2 .output');
            const text = output?.textContent || '';
            if (text.includes('Proof is valid')) return 'VALID';
            if (text.includes('Proof is not valid')) return 'INVALID';
            if (problem) return 'ERROR: ' + problem.textContent;
            return null;
        },
        undefined,
        { timeout: TIMEOUT },
    );

    const result = await verifyResult.jsonValue();
    console.log(`Verification result: ${result}`);

    const outputText = await page.locator('#page-sha2 .output').textContent();
    console.log(`Output log:\n${outputText}`);

    await browser.close();

    if (result === 'VALID') {
        console.log('SUCCESS: Proof verified correctly');
        process.exit(0);
    } else {
        console.log(`FAILURE: ${result}`);
        process.exit(1);
    }
}

try {
    await run();
} catch (e) {
    console.error(e);
    process.exit(1);
}
