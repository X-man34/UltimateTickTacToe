// Copies the policy networks the site offers from data/models/<name>/policyNetwork.uttn into public/networks/<name>/,
// so the .uttn files live in git once. The list is public/networks/networks.json.
import { copyFileSync, mkdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const web = join(dirname(fileURLToPath(import.meta.url)), '..')
const list = JSON.parse(readFileSync(join(web, 'public/networks/networks.json'), 'utf8'))
for (const { name, policy } of list) {
  const target = join(web, 'public', policy)
  mkdirSync(dirname(target), { recursive: true })
  copyFileSync(join(web, '../data/models', name, 'policyNetwork.uttn'), target)
}
console.log(`copied ${list.map((n) => n.name).join(', ')}`)
