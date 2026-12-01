# Honeypot dry run: summary

Jira SEN-114 | Requirement SEN-FR-29 | Test case TC-14

This is a short public summary of the honeypot dry run (Nov 17 to Nov 24, 2026). The full report, with screenshots and configuration details, is in the team's private honeypot Drive folder. The repo is public, so this summary leaves out anything that would help someone identify the honeypot: the admin port, hostnames, software versions, addresses and the VM name.

## Result

Outbound containment works. The honeypot uses two separate blocks: Azure network security group rules, and firewall rules on the VM for the honeypot service users. With both active, neither the honeypot users nor the admin user could resolve names, ping, open TCP connections or reach the Azure metadata service. A download test run inside the SSH decoy sent no packets and no DNS queries toward its target.

The honeypot ports stayed closed to the internet for the whole dry run. Only admin SSH (key only) was open, and only from the team's address.

## Steps

| Step | Status |
|---|---|
| Create the VM and move admin SSH off port 22 | Done |
| Install and configure the decoys and packet capture | Done |
| Memory check with everything running | Done (plenty of headroom) |
| One hour of capture rotation plus gzip check | **Open** |
| Apply the outbound rules on Azure and on the VM | Done |
| TC-14: curl, ping and dig from the VM all fail | Done. All of them worked before the lockdown and all failed after it |
| Honeypot user cannot reach the internet or the metadata service | Done |
| Pull data off the VM over admin SSH with outbound blocked | Done |
| Download test inside the decoy causes no outbound traffic | Done |
| Portal health check | **Open** |
| Kill switch trial with Arshan watching | **Open** |
| Final dry run cost | **Open** (8.76 CAD by Nov 23, including the old VM) |

## Why both blocks matter

Each block was tested on its own. The VM firewall rules stopped the honeypot users even before the Azure lockdown. The admin user could still reach the metadata service until the Azure rule for it was added. Each block covers a gap in the other.

## Decisions and next steps

- Kam approved the region and VM size on Nov 24. Both differ from the original plan because the student subscription only allows a few regions.
- The first VM, which would not restart after being stopped, is being deleted.
- The open steps are due Mon Nov 30 and are tracked on SEN-85 and SEN-86. Kam signs go-live on Dec 3.
